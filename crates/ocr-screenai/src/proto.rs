//! Hand-written prost messages for `chrome_screen_ai.proto` (only the
//! fields we read; unknown fields are skipped by prost). Field numbers come
//! from the descriptor shipped in owocr's `chrome_screen_ai_pb2.py`.

#[derive(Clone, PartialEq, prost::Message)]
pub struct Rect {
    #[prost(int32, tag = "1")]
    pub x: i32,
    #[prost(int32, tag = "2")]
    pub y: i32,
    #[prost(int32, tag = "3")]
    pub width: i32,
    #[prost(int32, tag = "4")]
    pub height: i32,
    #[prost(float, tag = "5")]
    pub angle: f32,
}

#[derive(Clone, PartialEq, prost::Message)]
pub struct SymbolBox {
    #[prost(message, optional, tag = "1")]
    pub bounding_box: Option<Rect>,
    #[prost(string, tag = "2")]
    pub utf8_string: String,
    #[prost(float, tag = "3")]
    pub confidence: f32,
}

#[derive(Clone, PartialEq, prost::Message)]
pub struct WordBox {
    #[prost(message, repeated, tag = "1")]
    pub symbols: Vec<SymbolBox>,
    #[prost(message, optional, tag = "2")]
    pub bounding_box: Option<Rect>,
    #[prost(string, tag = "3")]
    pub utf8_string: String,
    #[prost(bool, tag = "6")]
    pub has_space_after: bool,
    #[prost(int32, tag = "12")]
    pub direction: i32,
    #[prost(float, tag = "15")]
    pub confidence: f32,
}

#[derive(Clone, PartialEq, prost::Message)]
pub struct LineBox {
    #[prost(message, repeated, tag = "1")]
    pub words: Vec<WordBox>,
    #[prost(message, optional, tag = "2")]
    pub bounding_box: Option<Rect>,
    #[prost(string, tag = "3")]
    pub utf8_string: String,
    #[prost(string, tag = "4")]
    pub language: String,
    #[prost(int32, tag = "5")]
    pub block_id: i32,
    #[prost(int32, tag = "7")]
    pub direction: i32,
    #[prost(float, tag = "10")]
    pub confidence: f32,
    #[prost(int32, tag = "11")]
    pub paragraph_id: i32,
}

#[derive(Clone, PartialEq, prost::Message)]
pub struct VisualAnnotation {
    #[prost(message, repeated, tag = "2")]
    pub lines: Vec<LineBox>,
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum Direction {
    Unspecified = 0,
    LeftToRight = 1,
    RightToLeft = 2,
    TopToBottom = 3,
}
