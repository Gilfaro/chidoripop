//! Mining support: `AnkiConnect` client, screenshot encoding (WebP/AVIF) and
//! filling a freshly mined note's empty picture field.
//!
//! Hachidori (overlay mode) creates the note itself through the sharing
//! host; overlay mode cannot take screenshots, so after the note exists we
//! add the frame the text was OCR'd from.

pub mod encode;

use anyhow::{Context, Result, anyhow, bail};
use chidoripop_core::BgraImage;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::time::Duration;

pub use encode::{ImageFormat, encode};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AnkiConfig {
    pub fill_screenshot: bool,
    /// `AnkiConnect` URL; empty = the one Hachidori uses (via the bridge), else 127.0.0.1:8765.
    pub url: String,
    pub key: String,
    /// Hachidori Relay's Yomitan-compatible API, used to find which field
    /// the Template maps to `{screenshot}`.
    pub relay_api_url: String,
    /// Force a field name instead of reading the Template.
    pub picture_field: Option<String>,
    pub format: ImageFormat,
    /// 1-100.
    pub quality: u8,
    /// Downscale so the picture is at most this wide/high (0 = keep).
    pub max_width: u32,
    pub max_height: u32,
    /// AVIF encoder speed 1 (slow, small) – 10 (fast).
    pub avif_speed: u8,
    /// What the picture shows.
    pub screenshot_area: ScreenshotArea,
}

/// `window`: the whole target window, captured when the note is mined
/// (falls back to the OCR frame). `capture`: exactly the OCR'd area.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ScreenshotArea {
    #[default]
    Window,
    Capture,
}

impl Default for AnkiConfig {
    fn default() -> Self {
        Self {
            fill_screenshot: true,
            url: String::new(),
            key: String::new(),
            relay_api_url: "http://127.0.0.1:19633".into(),
            picture_field: None,
            format: ImageFormat::Webp,
            quality: 80,
            max_width: 1280,
            screenshot_area: ScreenshotArea::Window,
            max_height: 0,
            avif_speed: 9,
        }
    }
}

pub struct AnkiConnect {
    url: String,
    key: String,
    agent: ureq::Agent,
}

impl AnkiConnect {
    pub fn new(url: &str, key: &str) -> Self {
        let url = if url.trim().is_empty() {
            "http://127.0.0.1:8765".to_string()
        } else {
            url.trim().to_string()
        };
        let agent = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(20)))
            .build()
            .into();
        Self {
            url,
            key: key.to_string(),
            agent,
        }
    }

    pub fn invoke(&self, action: &str, params: Value) -> Result<Value> {
        let mut body = json!({ "action": action, "version": 6 });
        body["params"] = params;
        if !self.key.is_empty() {
            body["key"] = Value::String(self.key.clone());
        }
        // Serialized up front: a fixed Content-Length (AnkiConnect's small
        // HTTP server does not read chunked bodies).
        let bytes = serde_json::to_vec(&body)?;
        let mut resp = self
            .agent
            .post(&self.url)
            .header("Content-Type", "application/json")
            .send(&bytes[..])
            .with_context(|| format!("AnkiConnect {action} ({})", self.url))?;
        let reply: Value = resp.body_mut().read_json()?;
        if let Some(err) = reply.get("error").filter(|e| !e.is_null()) {
            bail!("AnkiConnect {action}: {err}");
        }
        Ok(reply.get("result").cloned().unwrap_or(Value::Null))
    }

    pub fn store_media(&self, filename: &str, data: &[u8]) -> Result<String> {
        use base64::Engine;
        let b64 = base64::engine::general_purpose::STANDARD.encode(data);
        let stored = self.invoke(
            "storeMediaFile",
            json!({ "filename": filename, "data": b64 }),
        )?;
        Ok(stored
            .as_str()
            .filter(|s| !s.is_empty())
            .unwrap_or(filename)
            .to_string())
    }
}

/// Fields mapped to `{screenshot}`/`{gif}` in the Template that made the
/// note, read from the relay's `/ankiCardFormats`.
fn template_picture_fields(relay: &str, template: Option<&str>, model: &str) -> Vec<String> {
    if relay.is_empty() {
        return Vec::new();
    }
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(4)))
        .build()
        .into();
    let url = format!("{}/ankiCardFormats", relay.trim_end_matches('/'));
    let formats: Vec<Value> = match agent.post(&url).send_json(json!({})) {
        Ok(mut r) => r.body_mut().read_json().unwrap_or_default(),
        Err(e) => {
            tracing::debug!("relay card formats unavailable: {e}");
            return Vec::new();
        }
    };
    let pick = formats
        .iter()
        .find(|f| template.is_some() && f.get("name").and_then(Value::as_str) == template)
        .or_else(|| {
            formats
                .iter()
                .find(|f| f.get("model").and_then(Value::as_str) == Some(model))
        });
    let Some(fields) = pick
        .and_then(|f| f.get("fields"))
        .and_then(Value::as_object)
    else {
        return Vec::new();
    };
    fields
        .iter()
        .filter(|(_, v)| {
            let text = v
                .as_str()
                .map(str::to_string)
                .or_else(|| v.get("value").and_then(Value::as_str).map(str::to_string));
            text.is_some_and(|t| {
                let t = t.to_ascii_lowercase();
                t.contains("{screenshot}") || t.contains("{gif}")
            })
        })
        .map(|(k, _)| k.clone())
        .collect()
}

const FALLBACK_FIELDS: &[&str] = &[
    "Picture",
    "Image",
    "Screenshot",
    "picture",
    "image",
    "screenshot",
];

pub struct NoteContext<'a> {
    pub note_id: i64,
    pub template: Option<&'a str>,
    /// `AnkiConnect` URL/key from Hachidori's settings, if known.
    pub url: Option<&'a str>,
    pub key: Option<&'a str>,
    /// Used in the media file name.
    pub source: &'a str,
}

/// Adds `frame` to the note's empty picture field(s). Returns the filled fields.
pub fn fill_note_picture(
    cfg: &AnkiConfig,
    ctx: &NoteContext,
    frame: &BgraImage,
) -> Result<Vec<String>> {
    let url = if cfg.url.is_empty() {
        ctx.url.unwrap_or("")
    } else {
        &cfg.url
    };
    let key = if cfg.key.is_empty() {
        ctx.key.unwrap_or("")
    } else {
        &cfg.key
    };
    let anki = AnkiConnect::new(url, key);
    let info = anki.invoke("notesInfo", json!({ "notes": [ctx.note_id] }))?;
    let info = info
        .get(0)
        .filter(|v| !v.is_null())
        .ok_or_else(|| anyhow!("note {} not found", ctx.note_id))?;
    let model = info.get("modelName").and_then(Value::as_str).unwrap_or("");
    let fields = info
        .get("fields")
        .and_then(Value::as_object)
        .ok_or_else(|| anyhow!("note has no fields"))?;
    let empty = |f: &str| {
        fields.get(f).is_some_and(|v| {
            v.get("value")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .is_empty()
        })
    };

    let mut targets: Vec<String> = match &cfg.picture_field {
        Some(f) => vec![f.clone()],
        None => template_picture_fields(&cfg.relay_api_url, ctx.template, model),
    };
    if targets.is_empty() {
        targets = FALLBACK_FIELDS
            .iter()
            .filter(|f| fields.contains_key(**f))
            .take(1)
            .map(std::string::ToString::to_string)
            .collect();
    }
    targets.retain(|f| empty(f));
    if targets.is_empty() {
        tracing::info!("note {}: no empty picture field to fill", ctx.note_id);
        return Ok(Vec::new());
    }

    let bytes = encode(
        frame,
        cfg.format,
        cfg.quality,
        cfg.max_width,
        cfg.max_height,
        cfg.avif_speed,
    )?;
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis());
    let safe: String = ctx
        .source
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .take(40)
        .collect();
    let name = format!(
        "chidoripop_{}_{stamp}.{}",
        if safe.is_empty() { "screen" } else { &safe },
        cfg.format.extension()
    );
    let stored = anki.store_media(&name, &bytes)?;
    let mut update = serde_json::Map::new();
    for f in &targets {
        update.insert(f.clone(), Value::String(format!("<img src=\"{stored}\">")));
    }
    anki.invoke(
        "updateNoteFields",
        json!({ "note": { "id": ctx.note_id, "fields": update } }),
    )?;
    Ok(targets)
}
