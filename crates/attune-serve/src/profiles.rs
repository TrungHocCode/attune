//! Profile lookup by path or by name (`serve --profile`, `attune run`).
//!
//! A bare name such as `qwen3-4b` resolves to `~/.attune/profiles/qwen3-4b.json`;
//! anything that looks like a path is used as-is. The profiles directory is
//! created on first use so saving a profile there never fails for a missing
//! parent.

use std::path::{Path, PathBuf};

use attune_profile::{MeasuredPerformance, Profile};

use crate::ServeError;

/// `~/.attune/profiles`, created if missing.
pub fn profiles_dir() -> Result<PathBuf, ServeError> {
    let dir = attune_fetch::home_dir()?.join("profiles");
    std::fs::create_dir_all(&dir).map_err(|source| ServeError::ProfilesDir {
        path: dir.display().to_string(),
        source,
    })?;
    Ok(dir)
}

/// Resolve a `--profile` argument to a file.
///
/// An existing path always wins. A bare name (no `/` or `\`) is looked up as
/// `profiles/<name>.json`, appending `.json` only when the name lacks it.
/// Anything else is an error that says where we looked and how to save one.
pub fn resolve_profile(arg: &str) -> Result<PathBuf, ServeError> {
    let direct = PathBuf::from(arg);
    if direct.is_file() {
        return Ok(direct);
    }

    let looks_like_path = arg.contains('/') || arg.contains('\\');
    if !looks_like_path {
        let dir = profiles_dir()?;
        let file_name = if arg.to_ascii_lowercase().ends_with(".json") {
            arg.to_string()
        } else {
            format!("{arg}.json")
        };
        let candidate = dir.join(file_name);
        if candidate.is_file() {
            return Ok(candidate);
        }
        return Err(ServeError::ProfileNotFound {
            arg: arg.to_string(),
            candidates: format!("{} or {}", direct.display(), candidate.display()),
        });
    }

    Err(ServeError::ProfileNotFound {
        arg: arg.to_string(),
        candidates: direct.display().to_string(),
    })
}

/// Every readable profile in `dir`, paired with its file path.
///
/// A missing directory, an unreadable entry or a document that does not parse
/// is skipped rather than failing the whole scan: callers use this for
/// display-only data, so one hand-edited profile must not hide the rest.
fn read_profiles_in(dir: &Path) -> Vec<(PathBuf, Profile)> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut profiles = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|ext| ext.to_str()) != Some("json") {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        let Ok(profile) = Profile::from_json_str(&text) else {
            continue;
        };
        profiles.push((path, profile));
    }
    profiles
}

/// Every saved profile in `~/.attune/profiles` (`*.json`), newest first is not
/// guaranteed; callers that need recency compare `measured_at` themselves.
///
/// Returns an empty list when the home directory or profile directory cannot
/// be reached, so `recommend`/`tune` still work on a bare machine.
pub fn saved_profiles() -> Vec<(PathBuf, Profile)> {
    profiles_dir().map_or_else(|_| Vec::new(), |dir| read_profiles_in(&dir))
}

/// Persist proxy-measured numbers into an existing profile (#12).
///
/// The document is updated through [`serde_json::Value`] rather than parsed
/// back into [`attune_profile::Profile`]: a profile written by a newer attune
/// may carry keys this build does not know, and a measurement should never
/// delete them. Only `measured_performance` is inserted; every prediction and
/// launch flag stays byte-for-byte identical.
pub fn record_measured(path: &Path, measured: &MeasuredPerformance) -> Result<(), ServeError> {
    let text = std::fs::read_to_string(path).map_err(|source| ServeError::ReadProfile {
        path: path.display().to_string(),
        source,
    })?;
    let mut value: serde_json::Value =
        serde_json::from_str(&text).map_err(|error| ServeError::ProfileWrite {
            path: path.display().to_string(),
            message: error.to_string(),
        })?;
    let object = value
        .as_object_mut()
        .ok_or_else(|| ServeError::ProfileWrite {
            path: path.display().to_string(),
            message: "profile JSON is not an object".to_string(),
        })?;
    let measured_value =
        serde_json::to_value(measured).map_err(|error| ServeError::ProfileWrite {
            path: path.display().to_string(),
            message: error.to_string(),
        })?;
    object.insert("measured_performance".to_string(), measured_value);
    let document =
        serde_json::to_string_pretty(&value).map_err(|error| ServeError::ProfileWrite {
            path: path.display().to_string(),
            message: error.to_string(),
        })?;
    std::fs::write(path, document).map_err(|source| ServeError::ProfileWrite {
        path: path.display().to_string(),
        message: source.to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_profiles_in_skips_bad_and_non_json_files() {
        let dir = std::env::temp_dir().join(format!(
            "attune-read-profiles-{}-{}",
            std::process::id(),
            line!()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");

        let mut good = Profile::default();
        good.name = "fast".to_string();
        std::fs::write(dir.join("fast.json"), good.to_json_string().expect("json"))
            .expect("write good");
        std::fs::write(dir.join("broken.json"), b"{ not json").expect("write broken");
        std::fs::write(dir.join("notes.txt"), b"ignore me").expect("write text");

        let found = read_profiles_in(&dir);
        assert_eq!(found.len(), 1, "{found:?}");
        assert_eq!(found[0].0, dir.join("fast.json"));
        assert_eq!(found[0].1.name, "fast");

        // A missing directory is empty, not an error.
        assert!(read_profiles_in(&dir.join("missing")).is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn record_measured_is_additive_and_keeps_unknown_keys() {
        let dir = std::env::temp_dir().join(format!("attune-measured-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let path = dir.join("profile.json");
        std::fs::write(
            &path,
            r#"{
                "profile_version": 3,
                "name": "keep-me",
                "unknown_future_key": { "nested": 7 },
                "expected_performance": { "tok_s": 63.2 }
            }"#,
        )
        .expect("write profile");

        let measured = attune_profile::MeasuredPerformance {
            tok_s: 48.7,
            ttft_ms: 312.5,
            tpot_ms: 20.5,
            samples: 3,
            source: "chat".to_string(),
            measured_at: 1_800_000_000,
        };
        record_measured(&path, &measured).expect("record measurement");

        let text = std::fs::read_to_string(&path).expect("read profile");
        let value: serde_json::Value = serde_json::from_str(&text).expect("json");
        assert_eq!(value["unknown_future_key"]["nested"], 7);
        assert!(
            (value["measured_performance"]["tok_s"]
                .as_f64()
                .unwrap_or(0.0)
                - 48.7)
                .abs()
                < 1e-9
        );
        assert_eq!(value["measured_performance"]["source"], "chat");
        // The prediction is untouched.
        assert!(
            (value["expected_performance"]["tok_s"]
                .as_f64()
                .unwrap_or(0.0)
                - 63.2)
                .abs()
                < 1e-9
        );

        let parsed = attune_profile::Profile::from_json_str(&text).expect("profile parses");
        assert_eq!(parsed.name, "keep-me");
        assert_eq!(parsed.measured_performance.expect("measured").samples, 3);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn profiles_resolve_by_path_and_name() {
        const CHILD_HOME: &str = "ATTUNE_TEST_PROFILES_HOME";
        let Some(root) = std::env::var_os(CHILD_HOME).map(PathBuf::from) else {
            let root = std::env::temp_dir().join(format!("attune-profiles-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&root);
            let output = std::process::Command::new(std::env::current_exe().expect("test binary"))
                .args([
                    "--exact",
                    "profiles::tests::profiles_resolve_by_path_and_name",
                ])
                .env(CHILD_HOME, &root)
                .env(attune_fetch::ENV_HOME, &root)
                .output()
                .expect("test profile discovery in a child");
            let _ = std::fs::remove_dir_all(&root);
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("1 passed"),
                "{stdout}\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        };

        let dir = profiles_dir().expect("profiles dir");
        assert_eq!(dir, root.join("profiles"));
        assert!(dir.is_dir());

        // An existing path wins, even outside the profiles dir.
        let loose = root.join("elsewhere.json");
        std::fs::write(&loose, b"{}").expect("write loose profile");
        assert_eq!(
            resolve_profile(&loose.display().to_string()).expect("existing path"),
            loose
        );

        // A bare name maps to profiles/<name>.json.
        std::fs::write(dir.join("fast.json"), b"{}").expect("write fast");
        assert_eq!(
            resolve_profile("fast").expect("bare name"),
            dir.join("fast.json")
        );

        // A name that already ends in .json is not doubled.
        std::fs::write(dir.join("slow.json"), b"{}").expect("write slow");
        assert_eq!(
            resolve_profile("slow.json").expect("suffixed name"),
            dir.join("slow.json")
        );

        // A missing name says where it looked and how to save one.
        let error = resolve_profile("missing").expect_err("missing name");
        let text = error.to_string();
        assert!(text.contains("missing.json"), "{text}");
        assert!(text.contains("attune tune --model"), "{text}");

        // A missing explicit path gets the same hint.
        let absent = root.join("nope").join("profile.json");
        let error = resolve_profile(&absent.display().to_string()).expect_err("missing path");
        assert!(error.to_string().contains("attune tune --model"), "{error}");
    }
}
