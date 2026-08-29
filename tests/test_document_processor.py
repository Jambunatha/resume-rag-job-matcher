from src.document_processor import DocumentProcessor

def test_section_detection():
    assert DocumentProcessor.detect_section("Skills: Python and SQL") == "Skills"
