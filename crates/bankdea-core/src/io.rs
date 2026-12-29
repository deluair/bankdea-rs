//! Zero-dependency streaming CSV parsing/writing and JSON serialization helpers in pure `std`.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Cursor, Write as IoWrite};
use std::path::Path;

use crate::data::{DeaDataset, EnvironmentalData, PanelDeaDataset};
use crate::error::{BankdeaError, Result};
use crate::linalg::DenseMatrix;

/// Single parsed CSV record yielded by [`CsvStreamReader`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CsvRecord {
    line: usize,
    fields: Vec<String>,
}

impl CsvRecord {
    /// Returns the 1-based starting line number of this CSV record.
    pub fn line(&self) -> usize {
        self.line
    }

    /// Returns all raw string fields in this record.
    pub fn fields(&self) -> &[String] {
        &self.fields
    }

    /// Consumes the record and returns the owned field vector.
    pub fn into_fields(self) -> Vec<String> {
        self.fields
    }

    /// Returns the trimmed string slice at zero-based column `col`.
    pub fn get_str(&self, col: usize) -> Result<&str> {
        self.fields
            .get(col)
            .map(|s| s.trim())
            .ok_or(BankdeaError::DimensionMismatch {
                expected: self.fields.len(),
                actual: col,
                context: "CsvRecord::get_str column index",
            })
    }

    /// Parses column `col` as a finite `f64`.
    pub fn get_f64(&self, col: usize, col_name: &str) -> Result<f64> {
        let raw = self.get_str(col)?;
        parse_f64_cell(raw, self.line, col_name)
    }

    /// Parses column `col` as an `i64`.
    pub fn get_i64(&self, col: usize, col_name: &str) -> Result<i64> {
        let raw = self.get_str(col)?;
        parse_i64_cell(raw, self.line, col_name)
    }
}

/// Fast, constant-memory streaming RFC-4180 CSV reader over any [`BufRead`] source.
pub struct CsvStreamReader<R: BufRead> {
    reader: R,
    headers: Vec<String>,
    line_buf: String,
    physical_line: usize,
    eof: bool,
}

impl CsvStreamReader<BufReader<File>> {
    /// Opens a CSV file at `path` with a 64 KiB buffer and parses its header row.
    pub fn from_path(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        let reader = BufReader::with_capacity(64 * 1024, file);
        Self::from_reader(reader)
    }
}

impl<'a> CsvStreamReader<Cursor<&'a [u8]>> {
    /// Creates a streaming CSV reader over an in-memory UTF-8 string slice.
    pub fn from_str_slice(input: &'a str) -> Result<Self> {
        Self::from_reader(Cursor::new(input.as_bytes()))
    }
}

impl<R: BufRead> CsvStreamReader<R> {
    /// Wraps any [`BufRead`] stream and immediately reads and validates the CSV header row.
    pub fn from_reader(reader: R) -> Result<Self> {
        let mut stream = Self {
            reader,
            headers: Vec::new(),
            line_buf: String::with_capacity(512),
            physical_line: 0,
            eof: false,
        };
        let Some((_hdr_line, headers)) = stream.read_raw_record(true)? else {
            return Err(BankdeaError::EmptyDataset);
        };
        if headers.is_empty() {
            return Err(BankdeaError::EmptyDataset);
        }
        stream.headers = headers;
        Ok(stream)
    }

    /// Returns the parsed header column names.
    pub fn headers(&self) -> &[String] {
        &self.headers
    }

    /// Finds the zero-based column index matching `name`.
    pub fn column_index(&self, name: &str) -> Result<usize> {
        self.headers
            .iter()
            .position(|h| h == name)
            .ok_or_else(|| BankdeaError::InvalidInput(format!("CSV column not found: {name}")))
    }

    /// Reads and validates the next data record (`Ok(None)` at EOF).
    pub fn next_record(&mut self) -> Result<Option<CsvRecord>> {
        let Some((rec_line, fields)) = self.read_raw_record(false)? else {
            return Ok(None);
        };
        let ncols = self.headers.len();
        if fields.len() != ncols {
            return Err(BankdeaError::ParseError {
                line: rec_line,
                message: format!("expected {ncols} columns, got {}", fields.len()),
            });
        }
        Ok(Some(CsvRecord {
            line: rec_line,
            fields,
        }))
    }

    fn read_raw_record(&mut self, strip_bom: bool) -> Result<Option<(usize, Vec<String>)>> {
        if self.eof {
            return Ok(None);
        }

        let mut current_row: Vec<String> = Vec::new();
        let mut current_field = String::new();
        let mut in_quotes = false;
        let mut field_started_quoted = false;
        let mut record_start_line = 0usize;
        let mut first_chunk = strip_bom;

        loop {
            self.line_buf.clear();
            let bytes_read = self.reader.read_line(&mut self.line_buf)?;
            if bytes_read == 0 {
                self.eof = true;
                if in_quotes {
                    return Err(BankdeaError::ParseError {
                        line: record_start_line.max(1),
                        message: "unterminated quoted CSV field".to_string(),
                    });
                }
                if !current_field.is_empty() || !current_row.is_empty() {
                    current_row.push(current_field);
                    if !(current_row.len() == 1 && current_row[0].is_empty()) {
                        return Ok(Some((record_start_line.max(1), current_row)));
                    }
                }
                return Ok(None);
            }

            self.physical_line += 1;
            if record_start_line == 0 {
                record_start_line = self.physical_line;
            }

            let slice = if first_chunk {
                first_chunk = false;
                self.line_buf
                    .strip_prefix('\u{feff}')
                    .unwrap_or(&self.line_buf)
            } else {
                &self.line_buf
            };

            let mut chars = slice.chars().peekable();
            while let Some(ch) = chars.next() {
                if in_quotes {
                    if ch == '"' {
                        if chars.peek() == Some(&'"') {
                            let _ = chars.next();
                            current_field.push('"');
                        } else {
                            in_quotes = false;
                        }
                    } else {
                        current_field.push(ch);
                    }
                } else {
                    match ch {
                        '"' => {
                            if current_field.is_empty() && !field_started_quoted {
                                in_quotes = true;
                                field_started_quoted = true;
                            } else {
                                return Err(BankdeaError::ParseError {
                                    line: self.physical_line,
                                    message: "unexpected quote inside unquoted CSV field"
                                        .to_string(),
                                });
                            }
                        }
                        ',' => {
                            current_row.push(std::mem::take(&mut current_field));
                            field_started_quoted = false;
                        }
                        '\r' => {
                            if chars.peek() == Some(&'\n') {
                                let _ = chars.next();
                            }
                            current_row.push(std::mem::take(&mut current_field));
                            field_started_quoted = false;
                            if current_row.len() == 1 && current_row[0].is_empty() {
                                current_row.clear();
                                record_start_line = 0;
                            } else {
                                return Ok(Some((record_start_line, current_row)));
                            }
                        }
                        '\n' => {
                            current_row.push(std::mem::take(&mut current_field));
                            field_started_quoted = false;
                            if current_row.len() == 1 && current_row[0].is_empty() {
                                current_row.clear();
                                record_start_line = 0;
                            } else {
                                return Ok(Some((record_start_line, current_row)));
                            }
                        }
                        other => {
                            if field_started_quoted && !other.is_whitespace() {
                                return Err(BankdeaError::ParseError {
                                    line: self.physical_line,
                                    message: "trailing characters after closing quote in CSV field"
                                        .to_string(),
                                });
                            }
                            if !field_started_quoted {
                                current_field.push(other);
                            }
                        }
                    }
                }
            }

            if !in_quotes
                && (!current_field.is_empty() || !current_row.is_empty() || field_started_quoted)
            {
                // Line ended at EOF without trailing newline.
                let was_quoted = field_started_quoted;
                current_row.push(std::mem::take(&mut current_field));
                if !(current_row.len() == 1 && current_row[0].is_empty() && !was_quoted) {
                    return Ok(Some((record_start_line, current_row)));
                }
                current_row.clear();
                record_start_line = 0;
            }
        }
    }
}

impl<R: BufRead> Iterator for CsvStreamReader<R> {
    type Item = Result<CsvRecord>;

    fn next(&mut self) -> Option<Self::Item> {
        match self.next_record() {
            Ok(Some(rec)) => Some(Ok(rec)),
            Ok(None) => None,
            Err(e) => Some(Err(e)),
        }
    }
}

/// In-memory tabular CSV representation with header column names and string rows.
#[derive(Debug, Clone)]
pub struct CsvTable {
    headers: Vec<String>,
    rows: Vec<Vec<String>>,
}

impl CsvTable {
    /// Creates a new [`CsvTable`] from headers and rows, validating uniform column counts.
    pub fn new(headers: Vec<String>, rows: Vec<Vec<String>>) -> Result<Self> {
        if headers.is_empty() {
            return Err(BankdeaError::EmptyDataset);
        }
        let ncols = headers.len();
        for (idx, row) in rows.iter().enumerate() {
            if row.len() != ncols {
                return Err(BankdeaError::ParseError {
                    line: idx + 2,
                    message: format!("expected {ncols} columns, got {}", row.len()),
                });
            }
        }
        Ok(Self { headers, rows })
    }

    /// Returns column header names.
    pub fn headers(&self) -> &[String] {
        &self.headers
    }

    /// Returns data rows.
    pub fn rows(&self) -> &[Vec<String>] {
        &self.rows
    }

    /// Finds the zero-based index of a column by exact header name.
    pub fn column_index(&self, name: &str) -> Result<usize> {
        self.headers
            .iter()
            .position(|h| h == name)
            .ok_or_else(|| BankdeaError::InvalidInput(format!("CSV column not found: {name}")))
    }

    /// Extracts a named column as trimmed `String` values.
    pub fn column_strings(&self, name: &str) -> Result<Vec<String>> {
        let idx = self.column_index(name)?;
        Ok(self
            .rows
            .iter()
            .map(|r| r[idx].trim().to_string())
            .collect())
    }

    /// Extracts and validates a named column as finite `f64` values.
    pub fn column_f64(&self, name: &str) -> Result<Vec<f64>> {
        let idx = self.column_index(name)?;
        let mut out = Vec::with_capacity(self.rows.len());
        for (r_i, row) in self.rows.iter().enumerate() {
            out.push(parse_f64_cell(&row[idx], r_i + 2, name)?);
        }
        Ok(out)
    }

    /// Extracts and validates a named column as `i64` integer values.
    pub fn column_i64(&self, name: &str) -> Result<Vec<i64>> {
        let idx = self.column_index(name)?;
        let mut out = Vec::with_capacity(self.rows.len());
        for (r_i, row) in self.rows.iter().enumerate() {
            out.push(parse_i64_cell(&row[idx], r_i + 2, name)?);
        }
        Ok(out)
    }
}

/// Parses an RFC-4180 CSV string with a header row.
pub fn parse_csv_str(input: &str) -> Result<CsvTable> {
    let mut stream = CsvStreamReader::from_str_slice(input)?;
    let headers = stream.headers().to_vec();
    let mut rows = Vec::new();
    while let Some(rec) = stream.next_record()? {
        rows.push(rec.into_fields());
    }
    CsvTable::new(headers, rows)
}

/// Streams and parses a CSV file from disk into a [`CsvTable`].
pub fn read_csv(path: &Path) -> Result<CsvTable> {
    let mut stream = CsvStreamReader::from_path(path)?;
    let headers = stream.headers().to_vec();
    let mut rows = Vec::new();
    while let Some(rec) = stream.next_record()? {
        rows.push(rec.into_fields());
    }
    CsvTable::new(headers, rows)
}

fn write_csv_field<W: IoWrite>(writer: &mut W, field: &str) -> Result<()> {
    let needs_quotes = field.contains([',', '"', '\n', '\r']);
    if needs_quotes {
        writer.write_all(b"\"")?;
        for ch in field.chars() {
            if ch == '"' {
                writer.write_all(b"\"\"")?;
            } else {
                let mut buf = [0_u8; 4];
                writer.write_all(ch.encode_utf8(&mut buf).as_bytes())?;
            }
        }
        writer.write_all(b"\"")?;
    } else {
        writer.write_all(field.as_bytes())?;
    }
    Ok(())
}

/// Writes a [`CsvTable`] to disk in RFC-4180 CSV format.
pub fn write_csv(path: &Path, table: &CsvTable) -> Result<()> {
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);

    for (idx, h) in table.headers().iter().enumerate() {
        if idx > 0 {
            writer.write_all(b",")?;
        }
        write_csv_field(&mut writer, h)?;
    }
    writer.write_all(b"\n")?;

    for row in table.rows() {
        for (idx, field) in row.iter().enumerate() {
            if idx > 0 {
                writer.write_all(b",")?;
            }
            write_csv_field(&mut writer, field)?;
        }
        writer.write_all(b"\n")?;
    }
    writer.flush()?;
    Ok(())
}

fn parse_f64_cell(raw: &str, line: usize, col_name: &str) -> Result<f64> {
    let s = raw.trim();
    let v: f64 = s.parse().map_err(|_| BankdeaError::ParseError {
        line,
        message: format!("invalid f64 '{s}' in column '{col_name}'"),
    })?;
    if !v.is_finite() {
        return Err(BankdeaError::ParseError {
            line,
            message: format!("non-finite f64 '{s}' in column '{col_name}'"),
        });
    }
    Ok(v)
}

fn parse_i64_cell(raw: &str, line: usize, col_name: &str) -> Result<i64> {
    let s = raw.trim();
    s.parse().map_err(|_| BankdeaError::ParseError {
        line,
        message: format!("invalid i64 '{s}' in column '{col_name}'"),
    })
}

/// Streams a single-period [`DeaDataset`] from a CSV file using specified column names.
pub fn load_dea_dataset_from_csv(
    path: &Path,
    id_col: &str,
    input_cols: &[&str],
    output_cols: &[&str],
) -> Result<DeaDataset> {
    if input_cols.is_empty() || output_cols.is_empty() {
        return Err(BankdeaError::EmptyDataset);
    }
    let mut stream = CsvStreamReader::from_path(path)?;
    let id_idx = stream.column_index(id_col)?;
    let in_indices: Vec<usize> = input_cols
        .iter()
        .map(|c| stream.column_index(c))
        .collect::<Result<Vec<_>>>()?;
    let out_indices: Vec<usize> = output_cols
        .iter()
        .map(|c| stream.column_index(c))
        .collect::<Result<Vec<_>>>()?;

    let mut dmu_ids = Vec::new();
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();

    while let Some(rec) = stream.next_record()? {
        dmu_ids.push(rec.get_str(id_idx)?.to_string());
        for (&col_i, &col_name) in in_indices.iter().zip(input_cols.iter()) {
            inputs.push(rec.get_f64(col_i, col_name)?);
        }
        for (&col_i, &col_name) in out_indices.iter().zip(output_cols.iter()) {
            outputs.push(rec.get_f64(col_i, col_name)?);
        }
    }

    if dmu_ids.is_empty() {
        return Err(BankdeaError::EmptyDataset);
    }

    DeaDataset::new(
        dmu_ids,
        input_cols.iter().map(|s| (*s).to_string()).collect(),
        output_cols.iter().map(|s| (*s).to_string()).collect(),
        inputs,
        outputs,
    )
}

/// Streams a balanced [`PanelDeaDataset`] from a stacked panel CSV file.
///
/// Periods are ordered lexicographically by `period_col`, and DMUs within subsequent
/// periods are aligned to the DMU order of the first period.
pub fn load_panel_dataset_from_csv(
    path: &Path,
    id_col: &str,
    period_col: &str,
    input_cols: &[&str],
    output_cols: &[&str],
) -> Result<PanelDeaDataset> {
    if input_cols.is_empty() || output_cols.is_empty() {
        return Err(BankdeaError::EmptyDataset);
    }
    let mut stream = CsvStreamReader::from_path(path)?;
    let id_idx = stream.column_index(id_col)?;
    let period_idx = stream.column_index(period_col)?;
    let in_indices: Vec<usize> = input_cols
        .iter()
        .map(|c| stream.column_index(c))
        .collect::<Result<Vec<_>>>()?;
    let out_indices: Vec<usize> = output_cols
        .iter()
        .map(|c| stream.column_index(c))
        .collect::<Result<Vec<_>>>()?;

    type ParsedObs = (usize, String, Vec<f64>, Vec<f64>);
    let mut grouped: BTreeMap<String, Vec<ParsedObs>> = BTreeMap::new();
    while let Some(rec) = stream.next_record()? {
        let line = rec.line();
        let period_label = rec.get_str(period_idx)?.to_string();
        let id = rec.get_str(id_idx)?.to_string();
        let mut x = Vec::with_capacity(in_indices.len());
        for (&col_i, &col_name) in in_indices.iter().zip(input_cols.iter()) {
            x.push(rec.get_f64(col_i, col_name)?);
        }
        let mut y = Vec::with_capacity(out_indices.len());
        for (&col_i, &col_name) in out_indices.iter().zip(output_cols.iter()) {
            y.push(rec.get_f64(col_i, col_name)?);
        }
        grouped
            .entry(period_label)
            .or_default()
            .push((line, id, x, y));
    }

    if grouped.is_empty() {
        return Err(BankdeaError::EmptyDataset);
    }
    if grouped.len() < 2 {
        return Err(BankdeaError::InsufficientObservations {
            required: 2,
            actual: grouped.len(),
            context: "load_panel_dataset_from_csv periods",
        });
    }

    let in_names: Vec<String> = input_cols.iter().map(|s| (*s).to_string()).collect();
    let out_names: Vec<String> = output_cols.iter().map(|s| (*s).to_string()).collect();

    let mut period_labels = Vec::with_capacity(grouped.len());
    let mut periods = Vec::with_capacity(grouped.len());
    let mut base_dmu_order: Option<Vec<String>> = None;

    let mut ordered_groups: Vec<(String, Vec<ParsedObs>)> = grouped.into_iter().collect();
    if ordered_groups.iter().all(|(k, _)| k.parse::<i64>().is_ok()) {
        ordered_groups.sort_by_key(|(k, _)| k.parse::<i64>().unwrap_or(0));
    }

    for (label, rows) in ordered_groups {
        let mut by_id: HashMap<String, (Vec<f64>, Vec<f64>)> = HashMap::with_capacity(rows.len());
        let mut seen_order = Vec::with_capacity(rows.len());
        for (line, id, x, y) in rows {
            if by_id.insert(id.clone(), (x, y)).is_some() {
                return Err(BankdeaError::UnbalancedPanel(format!(
                    "duplicate DMU '{id}' in period '{label}' (line {line})"
                )));
            }
            seen_order.push(id);
        }

        let ordered_ids = match &base_dmu_order {
            None => {
                base_dmu_order = Some(seen_order.clone());
                seen_order
            }
            Some(base) => {
                if by_id.len() != base.len() {
                    return Err(BankdeaError::UnbalancedPanel(format!(
                        "period '{label}' has {} DMUs, expected {}",
                        by_id.len(),
                        base.len()
                    )));
                }
                base.clone()
            }
        };

        let n = ordered_ids.len();
        let mut inputs = Vec::with_capacity(n * in_indices.len());
        let mut outputs = Vec::with_capacity(n * out_indices.len());

        for id in &ordered_ids {
            let (x, y) = by_id.remove(id).ok_or_else(|| {
                BankdeaError::UnbalancedPanel(format!("DMU '{id}' missing in period '{label}'"))
            })?;
            inputs.extend_from_slice(&x);
            outputs.extend_from_slice(&y);
        }

        let ds = DeaDataset::new(
            ordered_ids,
            in_names.clone(),
            out_names.clone(),
            inputs,
            outputs,
        )?;
        period_labels.push(label);
        periods.push(ds);
    }

    PanelDeaDataset::new(period_labels, periods)
}

/// Streams environmental covariates [`EnvironmentalData`] from a CSV file aligned to a dataset.
pub fn load_environmental_data_from_csv(
    path: &Path,
    covariate_cols: &[&str],
    include_intercept: bool,
) -> Result<EnvironmentalData> {
    if covariate_cols.is_empty() {
        return Err(BankdeaError::EmptyDataset);
    }
    let mut stream = CsvStreamReader::from_path(path)?;
    let cov_indices: Vec<usize> = covariate_cols
        .iter()
        .map(|c| stream.column_index(c))
        .collect::<Result<Vec<_>>>()?;

    let k = cov_indices.len();
    let mut data = Vec::new();
    let mut n = 0usize;
    while let Some(rec) = stream.next_record()? {
        for (&col_i, &col_name) in cov_indices.iter().zip(covariate_cols.iter()) {
            data.push(rec.get_f64(col_i, col_name)?);
        }
        n += 1;
    }
    if n == 0 {
        return Err(BankdeaError::EmptyDataset);
    }

    let raw_matrix = DenseMatrix::from_row_major(n, k, data)?;
    let names: Vec<String> = covariate_cols.iter().map(|s| (*s).to_string()).collect();
    if include_intercept {
        EnvironmentalData::with_intercept(names, &raw_matrix)
    } else {
        EnvironmentalData::new(names, raw_matrix, false)
    }
}

/// Minimal JSON DOM value for zero-dependency structured CLI and benchmark reporting.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// JSON numeric value (non-finite floats serialize as `null`).
    Number(f64),
    /// JSON integer value.
    Int(i64),
    /// JSON string.
    String(String),
    /// JSON array.
    Array(Vec<JsonValue>),
    /// Ordered JSON object preserving insertion order.
    Object(Vec<(String, JsonValue)>),
}

/// Escapes a string literal according to RFC 8259 JSON rules.
pub fn escape_json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Serializes a [`JsonValue`] to a compact JSON string.
pub fn to_json_compact(value: &JsonValue) -> String {
    let mut buf = String::new();
    write_json_value(value, &mut buf, None, 0);
    buf
}

/// Serializes a [`JsonValue`] to a human-readable pretty-printed JSON string.
pub fn to_json_pretty(value: &JsonValue) -> String {
    let mut buf = String::new();
    write_json_value(value, &mut buf, Some(2), 0);
    buf
}

fn write_json_value(value: &JsonValue, out: &mut String, indent: Option<usize>, depth: usize) {
    match value {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        JsonValue::Number(v) => {
            if v.is_finite() {
                use std::fmt::Write;
                let _ = write!(out, "{v}");
            } else {
                out.push_str("null");
            }
        }
        JsonValue::Int(i) => {
            use std::fmt::Write;
            let _ = write!(out, "{i}");
        }
        JsonValue::String(s) => out.push_str(&escape_json_str(s)),
        JsonValue::Array(items) => {
            if items.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                if let Some(step) = indent {
                    out.push('\n');
                    for _ in 0..(depth + 1) * step {
                        out.push(' ');
                    }
                }
                write_json_value(item, out, indent, depth + 1);
            }
            if let Some(step) = indent {
                out.push('\n');
                for _ in 0..depth * step {
                    out.push(' ');
                }
            }
            out.push(']');
        }
        JsonValue::Object(entries) => {
            if entries.is_empty() {
                out.push_str("{}");
                return;
            }
            out.push('{');
            for (idx, (k, v)) in entries.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                if let Some(step) = indent {
                    out.push('\n');
                    for _ in 0..(depth + 1) * step {
                        out.push(' ');
                    }
                }
                out.push_str(&escape_json_str(k));
                out.push(':');
                if indent.is_some() {
                    out.push(' ');
                }
                write_json_value(v, out, indent, depth + 1);
            }
            if let Some(step) = indent {
                out.push('\n');
                for _ in 0..depth * step {
                    out.push(' ');
                }
            }
            out.push('}');
        }
    }
}
