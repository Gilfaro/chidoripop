//! The Hachidori relay hosted inside chidoripop ([relay] in config.toml),
//! in place of the Hachidori Relay Anki add-on. It runs on its own thread
//! with a small tokio runtime. A port that is busy (the add-on is running
//! too) is reported once and retried every 10 s, like the add-on does.

use crate::config::RelayCfg;
use hachidori_relay::{ApiStatus, Relay};
use std::time::Duration;
use tokio::sync::watch;

const RETRY: Duration = Duration::from_secs(10);

/// What the relay reports to the app.
#[derive(Debug, Clone)]
pub enum RelayEvent {
    /// Listening on `port`; `api` says how the API fared.
    Listening {
        port: u16,
        api: Result<Option<u16>, String>,
    },
    /// The relay port can't be used (first failure only; it keeps retrying).
    Failed(String),
}

/// A running relay thread. Dropping it stops the relay.
pub struct RelayHost {
    cfg: RelayCfg,
    stop: watch::Sender<bool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl RelayHost {
    pub fn start(
        cfg: RelayCfg,
        events: impl Fn(RelayEvent) + Send + 'static,
    ) -> std::io::Result<Self> {
        let (stop, stopped) = watch::channel(false);
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        let c = cfg.clone();
        let thread = std::thread::Builder::new()
            .name("relay".into())
            .spawn(move || runtime.block_on(serve(c, stopped, events)))?;
        Ok(Self {
            cfg,
            stop,
            thread: Some(thread),
        })
    }

    pub fn cfg(&self) -> &RelayCfg {
        &self.cfg
    }
}

impl Drop for RelayHost {
    fn drop(&mut self) {
        self.stop.send_replace(true);
        // Wait so that a restarted relay can bind the port again.
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

async fn serve(cfg: RelayCfg, mut stopped: watch::Receiver<bool>, events: impl Fn(RelayEvent)) {
    let builder = Relay::builder()
        .port(cfg.port)
        .api_port((cfg.api_port != 0).then_some(cfg.api_port))
        .version(format!("chidoripop/{}", env!("CARGO_PKG_VERSION")));
    let mut warned = false;
    loop {
        match builder.clone().start() {
            Ok(mut relay) => {
                warned = false;
                let api = match relay.api() {
                    ApiStatus::Disabled => Ok(None),
                    ApiStatus::Listening(p) => Ok(Some(*p)),
                    ApiStatus::Failed(e) => Err(e.to_string()),
                };
                match &api {
                    Ok(Some(p)) => tracing::info!("relay on port {}, API on {p}", relay.port()),
                    Ok(None) => tracing::info!("relay on port {}, API off", relay.port()),
                    Err(e) => tracing::warn!("relay on port {}, API failed: {e}", relay.port()),
                }
                events(RelayEvent::Listening {
                    port: relay.port(),
                    api,
                });
                tokio::select! {
                    r = relay.closed() => {
                        relay.shutdown().await;
                        if let Err(e) = r {
                            tracing::warn!("relay stopped: {e}");
                            events(RelayEvent::Failed(e.to_string()));
                            warned = true;
                        }
                    }
                    _ = stopped.wait_for(|s| *s) => {
                        relay.shutdown().await;
                        tracing::info!("relay stopped");
                        return;
                    }
                }
            }
            Err(e) => {
                if !warned {
                    warned = true;
                    tracing::warn!("relay: {e}; retrying every {} s", RETRY.as_secs());
                    events(RelayEvent::Failed(e.to_string()));
                }
            }
        }
        tokio::select! {
            () = tokio::time::sleep(RETRY) => {}
            _ = stopped.wait_for(|s| *s) => return,
        }
    }
}
