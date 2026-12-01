//! An application-owned inference server using loopback sockets.

use std::path::PathBuf;
use std::time::Duration;

use attune_hal::HardwareInfo;

use crate::launcher::launch_backend;
use crate::{
    DownloadConsent, Proxy, ProxyConfig, ServeDevice, ServeError, ServeOptions, Serving,
    ShutdownSignal,
};

const LOOPBACK: &str = "127.0.0.1";

/// A ready local proxy and its upstream process. Dropping it releases both.
pub struct LocalServing {
    /// The model and device used by the backend.
    pub backend: Serving,
    proxy: Proxy,
}

impl LocalServing {
    /// The address of the OpenAI-compatible local endpoint.
    pub fn url(&self) -> String {
        format!("http://{}", self.proxy.local_addr())
    }

    /// Serve requests until stopped or until the backend exits.
    pub fn run(mut self, shutdown: &ShutdownSignal) -> Result<(), ServeError> {
        self.proxy.run_checked(shutdown, || {
            self.backend.guard.check_alive().map_err(ServeError::from)
        })
    }
}

/// Launch a saved profile for an application, with OS-selected loopback ports.
///
/// The application chooses when to stop through `shutdown`. When `download` is
/// true, a missing model with a pinned source is downloaded (with `progress`
/// reporting bytes done/total) instead of failing with
/// [`ServeError::DownloadNeeded`]. The profile must reference a local model.
/// Cached hardware identity can be reused, and available RAM is measured again
/// before launch.
pub fn launch_local(
    profile: PathBuf,
    device: ServeDevice,
    download: bool,
    hardware: Option<&HardwareInfo>,
    shutdown: &ShutdownSignal,
    progress: &mut (dyn FnMut(u64, u64) + Send),
) -> Result<LocalServing, ServeError> {
    let options = ServeOptions {
        profile,
        llama_server: None,
        device,
        host: LOOPBACK.into(),
        port: 0,
        timeout: Duration::from_secs(90),
        force: false,
        download: if download {
            DownloadConsent::Yes
        } else {
            DownloadConsent::No
        },
        progress: |_, _| {},
    };
    let backend = launch_backend(&options, hardware, shutdown, true, progress)?;
    let proxy = Proxy::bind(&ProxyConfig {
        listen: LOOPBACK.into(),
        listen_port: 0,
        upstream_base: format!("http://{}", backend.upstream),
        upstream_pid: Some(backend.guard.pid()),
        api_key: std::env::var("ATTUNE_API_KEY")
            .ok()
            .filter(|key| !key.trim().is_empty()),
    })?;
    Ok(LocalServing { backend, proxy })
}
