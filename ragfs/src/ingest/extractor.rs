use std::io::Read;
use std::path::Path;

use roxmltree::Document;

/// Extract plain text from `bytes`, dispatching on `path` extension.
/// Avoids a second disk read when the caller already has the file's bytes.
pub fn extract_text_from_bytes(path: &Path, bytes: &[u8]) -> std::io::Result<String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase());

    match ext.as_deref() {
        Some("pdf") => extract_pdf_from_bytes(bytes),
        Some("docx") => extract_docx_bytes(bytes),
        Some("pptx") => extract_pptx_bytes(bytes),
        Some(_) => std::str::from_utf8(bytes)
            .map(|s| s.to_string())
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e)),
        None => std::str::from_utf8(bytes)
            .map(|s| s.to_string())
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e)),
    }
}

/// Extract plain text from a file at `path`, dispatching on extension.
pub fn extract_text(path: &Path) -> std::io::Result<String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase());

    match ext.as_deref() {
        Some("pdf") => extract_pdf(path),
        Some("docx") => extract_docx(path),
        Some("pptx") => extract_pptx(path),
        _ => std::fs::read_to_string(path),
    }
}

fn extract_pdf(path: &Path) -> std::io::Result<String> {
    pdf_extract::extract_text(path).map_err(|e| {
        std::io::Error::new(std::io::ErrorKind::Other, format!("pdf extract: {e}"))
    })
}

fn extract_pdf_from_bytes(bytes: &[u8]) -> std::io::Result<String> {
    pdf_extract::extract_text_from_mem(bytes).map_err(|e| {
        std::io::Error::new(std::io::ErrorKind::Other, format!("pdf extract: {e}"))
    })
}

fn extract_docx(path: &Path) -> std::io::Result<String> {
    let bytes = std::fs::read(path)?;
    extract_docx_bytes(&bytes)
}

fn extract_docx_bytes(bytes: &[u8]) -> std::io::Result<String> {
    read_zip_xml_text(bytes, &["word/document.xml", "word/comments.xml", "word/footnotes.xml"])
}

fn extract_pptx(path: &Path) -> std::io::Result<String> {
    let bytes = std::fs::read(path)?;
    extract_pptx_bytes(&bytes)
}

fn extract_pptx_bytes(bytes: &[u8]) -> std::io::Result<String> {
    let mut reader = zip::ZipArchive::new(std::io::Cursor::new(bytes))
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, format!("pptx open: {e}")))?;

    let mut slide_xml_names: Vec<String> = (1..=reader.len())
        .map(|i| format!("ppt/slides/slide{i}.xml"))
        .collect();

    let ordered: Vec<&str> = slide_xml_names.iter().map(|s| s.as_str()).collect();

    let mut out = String::new();
    for name in &ordered {
        let xml = match zip_read_string(&mut reader, name) {
            Ok(s) => s,
            Err(_) => continue,
        };
        let text = xml_text_content(&xml);
        if !text.is_empty() {
            if !out.is_empty() && !out.ends_with('\n') {
                out.push('\n');
            }
            out.push_str(&format!("## {name}\n"));
            out.push_str(&text);
            out.push('\n');
        }
    }

    for i in 1..=reader.len() {
        let name = format!("ppt/notesSlides/notesSlide{i}.xml");
        if let Ok(xml) = zip_read_string(&mut reader, &name) {
            let text = xml_text_content(&xml);
            if !text.is_empty() {
                if !out.ends_with('\n') {
                    out.push('\n');
                }
                out.push_str(&format!("## {name}\n"));
                out.push_str(&text);
                out.push('\n');
            }
        }
    }

    if let Ok(xml) = zip_read_string(&mut reader, "docProps/core.xml") {
        let text = xml_text_content(&xml);
        if !text.is_empty() {
            out.push_str("## docProps/core.xml\n");
            out.push_str(&text);
            out.push('\n');
        }
    }

    if out.is_empty() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "pptx: no slide content extracted",
        ));
    }
    Ok(out)
}

fn read_zip_xml_text(zip_bytes: &[u8], names: &[&str]) -> std::io::Result<String> {
    let mut reader = zip::ZipArchive::new(std::io::Cursor::new(zip_bytes))
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, format!("zip open: {e}")))?;
    let mut out = String::new();
    for name in names {
        let xml = match zip_read_string(&mut reader, name) {
            Ok(s) => s,
            Err(_) => continue,
        };
        let text = xml_text_content(&xml);
        if !text.is_empty() {
            if !out.is_empty() && !out.ends_with('\n') {
                out.push('\n');
            }
            out.push_str(&text);
            out.push('\n');
        }
    }
    Ok(out)
}

fn zip_read_string<R: std::io::Read + std::io::Seek>(
    archive: &mut zip::ZipArchive<R>,
    name: &str,
) -> std::io::Result<String> {
    let mut entry = archive
        .by_name(name)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::NotFound, format!("{name}: {e}")))?;
    let mut s = String::new();
    entry.read_to_string(&mut s)?;
    Ok(s)
}

fn xml_text_content(xml: &str) -> String {
    let doc = match Document::parse(xml) {
        Ok(d) => d,
        Err(_) => return String::new(),
    };
    let mut s = String::new();
    gather_text(&doc.root_element(), &mut s);
    s.trim().to_string()
}

fn gather_text(node: &roxmltree::Node, out: &mut String) {
    for n in node.descendants() {
        match n.tag_name().name() {
            "t" | "a:t" => {
                if let Some(text) = n.text() {
                    out.push_str(text);
                    out.push(' ');
                }
            }
            "p" => {
                if !out.is_empty() && !out.ends_with('\n') {
                    out.push('\n');
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_text_passthrough() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.txt");
        std::fs::write(&p, "hello world").unwrap();
        assert_eq!(extract_text(&p).unwrap(), "hello world");
    }

    #[test]
    fn unknown_extension_falls_back_to_read_to_string() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("notes");
        std::fs::write(&p, "raw bytes ok").unwrap();
        assert_eq!(extract_text(&p).unwrap(), "raw bytes ok");
    }
}
