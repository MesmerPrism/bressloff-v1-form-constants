use std::{fs, process::Command};

#[test]
fn ring_still_is_retinal_and_binary() {
    let path = std::env::temp_dir().join(format!("ring-{}.json", std::process::id()));
    assert!(Command::new(env!("CARGO_BIN_EXE_bressloff-v1"))
        .args([
            "bressloff-geometry",
            "--presets",
            "fig29_roll_noncontoured",
            "--source-profile-dir",
            "absent",
            "--out"
        ])
        .arg(&path)
        .status()
        .unwrap()
        .success());
    let report: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    fs::remove_file(path).unwrap();
    let row = &report["stills"][0];
    use base64::Engine;
    let frame = base64::engine::general_purpose::STANDARD
        .decode(row["image"]["data_base64"].as_str().unwrap())
        .unwrap();
    let n = row["width"].as_u64().unwrap() as usize;
    assert!(frame.chunks(n).any(|line| line != &frame[..n]));
    assert!(frame.iter().all(|&x| x == 0 || x == 255));
    assert!((0..n).all(|x| (0..n).all(|y| frame[x * n + y] == frame[y * n + x])));
    assert_eq!(row["acceptance"]["passes_thresholds"], false);
    assert_eq!(report["compared_still_count"], 0);
}
