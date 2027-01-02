// The parts every section of the report is made of: one sentence for this run, a few rows, and the technical rest folded
// away. Included by report_generator.cpp inside its unnamed namespace.

/// Rows of a card: label and value, both HTML (text marks, or escaped with html_escape).
using NoteRows = std::vector<std::pair<std::string, std::string>>;

/// Something a person should know of and can do something about.
struct Finding {
    std::string text;    // HTML
    std::string action;  // HTML, what to do
};
using Findings = std::vector<Finding>;

void add_finding(Findings& findings, const std::string& text, const std::string& action) {
    findings.push_back({text, action});
}

std::string note_rows(const NoteRows& rows) {
    if (rows.empty()) return "";
    std::string html = "<table class=\"kv\"><tbody>";
    for (const auto& [label, value] : rows) html += "<tr><th>" + label + "</th><td>" + value + "</td></tr>";
    return html + "</tbody></table>";
}

/// Folded away: hashes, step times, whole tables, long charts.
std::string expert_details(const std::string& html) {
    if (html.empty()) return "";
    return "<details class=\"expert\"><summary>" + tr("expert.title") + "</summary>" + html + "</details>";
}

/// A short card. `status`: "ok" (nothing to say), "warn" (stands out, there is something to do), "bad" (failed),
/// "info" (left out or neutral).
std::string note_card(const std::string& title, const std::string& sentence, const NoteRows& rows,
                      const std::string& status, const std::string& expert_html = "") {
    std::string badge;
    if (status == "warn" || status == "bad") {
        badge = "<span class=\"badge " + status + "\">" + tr("card." + status) + "</span>";
    }
    std::string html = "<article class=\"card " + status + "\">";
    // A section with one card needs no second title.
    if (!title.empty() || !badge.empty()) html += "<h3>" + title + badge + "</h3>";
    if (!sentence.empty()) html += "<p class=\"verdict\">" + sentence + "</p>";
    return html + note_rows(rows) + expert_details(expert_html) + "</article>";
}

/// The width of a star at half of its height in the result, in px: the number the web interface shows. NAN if not measured.
double result_star_width(const fs::path& run_dir) {
    const json quality = read_json_if_exists(run_dir / "artifacts" / "image_quality.json");
    if (!quality.is_object() || !quality.contains("star_profiles")) return NAN;
    const json& stars = quality["star_profiles"];
    if (json_string_or(stars, "status", "") != "measured") return NAN;
    const double width = json_number_or(stars, "halfmax_diameter_px", NAN);
    return width > 0.0 ? width : NAN;
}
