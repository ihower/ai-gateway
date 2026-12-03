//! 日誌檔依 service 分檔，chat 依群組分檔。

use ai_gateway::logging;

fn read(dir: &std::path::Path, prefix: &str) -> String {
    let date = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .find(|n| n.starts_with(&format!("{prefix}.")))
        .unwrap_or_else(|| panic!("no file for {prefix}"));
    std::fs::read_to_string(dir.join(date)).unwrap()
}

#[test]
fn access_logs_are_split_by_service() {
    let dir = tempfile::tempdir().unwrap();
    let (subscriber, guards) = logging::subscriber(Some(dir.path()), 3).unwrap();
    tracing::subscriber::with_default(subscriber, || {
        tracing::info!(name: "access_embedding", target: "access", request_id = "r-emb", "request");
        tracing::info!(name: "access_reranker", target: "access", request_id = "r-rr", "request");
        tracing::info!(name: "access_decision", target: "access", request_id = "r-dec", "request");
        tracing::info!(name: "access_chat", target: "access", request_id = "r-ocr", group = "ocr", "request");
        tracing::info!(name: "access_chat", target: "access", request_id = "r-plamo", group = "plamo", "request");
        tracing::info!(name: "access", target: "access", request_id = "r-other", "request");
        tracing::warn!("retrying on another backend");
    });
    drop(guards);

    let main = read(dir.path(), "ai-gateway.log");
    assert!(main.contains("r-other") && main.contains("retrying"), "{main}");
    for (service, id) in [("embedding", "r-emb"), ("reranker", "r-rr"), ("decision", "r-dec"), ("chat-ocr", "r-ocr"), ("chat-plamo", "r-plamo")] {
        let text = read(dir.path(), &format!("ai-gateway-{service}.log"));
        assert_eq!(text.lines().count(), 1, "{service}: {text}");
        assert!(text.contains(id) && text.contains(r#""target":"access""#), "{service}: {text}");
        assert!(!main.contains(id), "{id} also in main log");
    }
}
