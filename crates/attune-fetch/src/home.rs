use std::path::PathBuf;

use crate::FetchError;

/// Overrides the home dir (tests, portable installs).
pub const ENV_HOME: &str = "ATTUNE_HOME";

/// `$ATTUNE_HOME`, else `~/.attune` (`%USERPROFILE%\.attune` on Windows).
/// Created if missing.
pub fn home_dir() -> Result<PathBuf, FetchError> {
    let dir = match std::env::var_os(ENV_HOME).filter(|v| !v.is_empty()) {
        Some(dir) => PathBuf::from(dir),
        None => {
            let user = if cfg!(windows) { "USERPROFILE" } else { "HOME" };
            let base = std::env::var_os(user)
                .filter(|v| !v.is_empty())
                .ok_or_else(|| FetchError::Home(format!("${user} is not set")))?;
            PathBuf::from(base).join(".attune")
        }
    };
    std::fs::create_dir_all(&dir).map_err(|err| FetchError::io(&dir, err))?;
    Ok(dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn home_dir_honours_attune_home() {
        const CHILD_HOME: &str = "ATTUNE_TEST_HOME_DIR";
        if let Some(expected) = std::env::var_os(CHILD_HOME).map(PathBuf::from) {
            assert_eq!(home_dir().expect("home"), expected);
            assert!(expected.is_dir());
            return;
        }
        let dir = std::env::temp_dir().join(format!("attune-home-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let output = std::process::Command::new(std::env::current_exe().expect("test binary"))
            .args(["--exact", "home::tests::home_dir_honours_attune_home"])
            .env(CHILD_HOME, &dir)
            .env(ENV_HOME, &dir)
            .output()
            .expect("test the home override in a child");
        let _ = std::fs::remove_dir_all(&dir);
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("1 passed"),
            "{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}
