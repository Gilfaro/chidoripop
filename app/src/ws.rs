//! Localhost WebSocket for the Electron overlay host: one client at a time,
//! JSON text frames in both directions (`chidoripop_ipc` messages).

use std::net::TcpListener;
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tungstenite::{Message, accept};

#[derive(Clone)]
pub struct WsServer {
    out: Arc<Mutex<Option<Sender<String>>>>,
}

impl WsServer {
    /// `incoming` gets every text frame from the client.
    pub fn start(
        port: u16,
        incoming: impl Fn(String) + Send + Sync + 'static,
    ) -> std::io::Result<Self> {
        let listener = TcpListener::bind(("127.0.0.1", port))?;
        let out: Arc<Mutex<Option<Sender<String>>>> = Arc::new(Mutex::new(None));
        let slot = out.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let _ = stream.set_nodelay(true);
                let _ = stream.set_read_timeout(Some(Duration::from_millis(30)));
                let mut ws = match accept(stream) {
                    Ok(ws) => ws,
                    Err(e) => {
                        tracing::warn!("websocket handshake: {e}");
                        continue;
                    }
                };
                tracing::info!("overlay host connected");
                let (tx, rx): (Sender<String>, Receiver<String>) = channel();
                *slot
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(tx);
                'conn: loop {
                    loop {
                        match rx.try_recv() {
                            Ok(text) => {
                                if ws.send(Message::text(text)).is_err() {
                                    break 'conn;
                                }
                            }
                            Err(TryRecvError::Empty) => break,
                            Err(TryRecvError::Disconnected) => break 'conn,
                        }
                    }
                    match ws.read() {
                        Ok(Message::Text(t)) => incoming(t.to_string()),
                        Ok(Message::Close(_)) => break,
                        Ok(_) => {}
                        Err(tungstenite::Error::Io(e))
                            if matches!(
                                e.kind(),
                                std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                            ) => {}
                        Err(_) => break,
                    }
                }
                *slot
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
                tracing::info!("overlay host disconnected");
            }
        });
        Ok(Self { out })
    }

    pub fn send(&self, json: String) -> bool {
        self.out
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .is_some_and(|tx| tx.send(json).is_ok())
    }

    pub fn connected(&self) -> bool {
        self.out
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_some()
    }
}
