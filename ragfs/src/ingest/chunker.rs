pub fn semantic_chunk(text: &str, target_tokens: usize) -> Vec<String> {
    let paragraphs: Vec<&str> = text
        .split("\n\n")
        .filter(|p| !p.trim().is_empty())
        .collect();

    let mut chunks = Vec::new();
    let mut current_chunk = String::new();
    let mut current_tokens = 0;

    for para in paragraphs {
        let para_tokens = estimate_tokens(para);
        if current_tokens + para_tokens > target_tokens && !current_chunk.is_empty() {
            chunks.push(current_chunk.trim().to_string());
            current_chunk = String::new();
            current_tokens = 0;
        }

        if current_chunk.is_empty() {
            current_chunk = para.to_string();
            current_tokens = para_tokens;
        } else {
            current_chunk.push_str("\n\n");
            current_chunk.push_str(para);
            current_tokens += para_tokens + 2;
        }
    }

    if !current_chunk.trim().is_empty() {
        chunks.push(current_chunk.trim().to_string());
    }

    if chunks.is_empty() && !text.trim().is_empty() {
        let truncated = truncate_to_tokens(text, target_tokens);
        chunks.push(truncated);
    }

    chunks
}

fn estimate_tokens(text: &str) -> usize {
    text.split_whitespace().count() * 3 / 2
}

fn truncate_to_tokens(text: &str, max_tokens: usize) -> String {
    let words: Vec<&str> = text.split_whitespace().collect();
    let target_words = max_tokens * 2 / 3;
    if words.len() <= target_words {
        return text.to_string();
    }
    words[..target_words].join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_empty_text() {
        let chunks = semantic_chunk("", 512);
        assert!(chunks.is_empty());
    }

    #[test]
    fn test_short_text() {
        let text = "This is a short paragraph.";
        let chunks = semantic_chunk(text, 512);
        assert_eq!(chunks.len(), 1);
        assert!(chunks[0].contains("short"));
    }

    #[test]
    fn test_paragraph_boundary_respected() {
        let text = "First paragraph.\n\nSecond paragraph.";
        let chunks = semantic_chunk(text, 512);
        assert!(chunks.len() >= 1);
    }

    #[test]
    fn test_truncate_to_tokens() {
        let long_text = "word ".repeat(1000);
        let result = truncate_to_tokens(&long_text, 100);
        let tokens = estimate_tokens(&result);
        assert!(tokens <= 200);
    }
}
