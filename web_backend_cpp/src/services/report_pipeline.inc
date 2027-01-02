// The top of the report (the picture, one sentence, the facts) and the sections up to registration: the run itself,
// the frames, calibration, brightness, alignment and the single frames. Included by report_generator.cpp inside its
// unnamed namespace. All texts are in the block "texts" of report_<lang>.json under "pipe.".

/// The text "pipe.<key>", or its form for one where `count` is 1.
std::string counted(const std::string& key, double count, const std::vector<std::string>& args = {});

/// A string of the run (a file name, a value of an artifact), shown as it is in both languages.
std::string raw_text(const std::string& value) {
    return tr("raw", {html_escape(value)});
}

std::string pipe(const std::string& key, const std::vector<std::string>& args = {}) {
    return tr("pipe." + key, args);
}

std::string counted(const std::string& key, double count, const std::vector<std::string>& args) {
    return pipe(count == 1.0 ? key + "_one" : key, args);
}

/// The text of `key` if the report knows the code, else the code as it is.
std::string known_text(const std::string& prefix, const std::string& code, std::initializer_list<const char*> known) {
    for (const char* one : known) {
        if (code == one) return pipe(prefix + "." + code);
    }
    return raw_text(code);
}

std::string status_text(const std::string& status) {
    return known_text("status", status, {"ok", "completed", "failed", "aborted", "running", "skipped", "pending", "error",
                                         "unknown", "final_image_ready"});
}

std::string phase_text(const std::string& phase) {
    return known_text("phase", phase, {"SCAN_INPUT", "CHANNEL_SPLIT", "NORMALIZATION", "REGISTRATION", "NORMALIZED_CACHE",
                                       "SAMPLING_GEOMETRY", "COMMON_OVERLAP", "SOURCE_QUALITY_MAPS", "GLOBAL_QUALITY",
                                       "FORWARD_DRIZZLE", "MULTIBAND", "STACKING", "ASTROMETRY", "BGE", "PCC",
                                       "HYPERMETRIC_STRETCH"});
}

std::string event_time(const json& ev) {
    return json_string_or(ev, "ts", json_string_or(ev, "timestamp", ""));
}

/// "2027-01-02T02:03:05Z" in the way of the language.
std::string date_text(const std::string& ts, bool with_time) {
    if (ts.size() < 10) return tr("not_measured");
    const std::vector<std::string> parts = {html_escape(ts.substr(0, 4)), html_escape(ts.substr(5, 2)),
                                            html_escape(ts.substr(8, 2)),
                                            ts.size() >= 16 ? html_escape(ts.substr(11, 5)) : std::string()};
    return pipe(with_time && ts.size() >= 16 ? "datetime" : "date", parts);
}

std::string duration_text(double seconds) {
    if (!std::isfinite(seconds) || seconds < 0.0) return tr("not_measured");
    if (seconds < 60.0) return pipe("seconds", {tr_num(seconds, seconds < 10.0 ? 1 : 0)});
    const long long minutes = std::llround(seconds / 60.0);
    if (minutes < 60) return pipe("minutes", {tr_int(static_cast<double>(minutes))});
    return pipe("hours", {tr_int(static_cast<double>(minutes / 60)), tr_int(static_cast<double>(minutes % 60))});
}

std::string percent_text(double share, int precision = 1) {
    return std::isfinite(share) ? pipe("percent", {tr_num(share * 100.0, precision)}) : tr("not_measured");
}

double seconds_between(const std::string& from, const std::string& to) {
    const auto a = parse_iso_utc_seconds(from);
    const auto b = parse_iso_utc_seconds(to);
    return a && b ? std::max(0.0, *b - *a) : NAN;
}

double median_of_values(const std::vector<double>& values) {
    const auto stats = basic_stats(values);
    return stats.n > 0 ? stats.median : NAN;
}

std::string table_html(const std::vector<std::string>& heads, const std::vector<std::vector<std::string>>& rows) {
    std::string html = "<table class=\"data-table\"><thead><tr>";
    for (const auto& head : heads) html += "<th>" + head + "</th>";
    html += "</tr></thead><tbody>";
    for (const auto& row : rows) {
        html += "<tr>";
        for (const auto& cell : row) html += "<td>" + cell + "</td>";
        html += "</tr>";
    }
    return html + "</tbody></table>";
}

std::string chart_with_text(const std::string& svg, const std::string& key) {
    return make_chart_row({svg, "<p>" + pipe(key) + "</p>"});
}

// ---- The run: passes and phases ---------------------------------------------

struct PhaseRun {
    std::string phase;
    std::string status;  // "" while it has no end
    std::string reason;
    double seconds = NAN;
};

/// One pass of the run: its start, or a resume.
struct RunPass {
    std::string started, ended, last;
    std::string end_status, resume_from;
    std::vector<PhaseRun> phases;
    bool has_end = false;
};

std::vector<RunPass> run_passes(const std::vector<json>& events) {
    std::vector<RunPass> passes;
    std::map<std::string, std::string> starts;
    auto open = [&](const std::string& ts) {
        passes.push_back({});
        passes.back().started = ts;
        passes.back().last = ts;
        starts.clear();
    };
    for (const auto& ev : events) {
        const auto type = json_string_or(ev, "type", "");
        const auto ts = event_time(ev);
        if (type == "run_start") {
            if (passes.empty() || passes.back().has_end || !passes.back().phases.empty()) open(ts);
        } else if (type == "phase_start" && (passes.empty() || passes.back().has_end)) {
            open(ts);
        }
        if (passes.empty()) continue;
        RunPass& pass = passes.back();
        if (!ts.empty() && !pass.has_end) pass.last = ts;
        const auto phase = phase_name_from_event(ev);
        if (type == "phase_start") {
            starts[phase] = ts;
            pass.phases.push_back({phase, "", "", NAN});
        } else if (type == "phase_end") {
            auto it = std::find_if(pass.phases.rbegin(), pass.phases.rend(),
                                   [&](const PhaseRun& one) { return one.phase == phase && one.status.empty(); });
            if (it == pass.phases.rend()) continue;
            it->status = json_string_or(ev, "status", "unknown");
            it->reason = json_string_or(ev, "reason", json_string_or(ev, "error", ""));
            it->seconds = seconds_between(starts[phase], ts);
        } else if (type == "run_end") {
            pass.has_end = true;
            pass.ended = ts;
            pass.end_status = json_string_or(ev, "status", "");
            pass.resume_from = json_string_or(ev, "resume_from", "");
        }
    }
    for (auto& pass : passes) {
        if (pass.resume_from.empty() && &pass != &passes.front() && !pass.phases.empty()) {
            pass.resume_from = pass.phases.front().phase;
        }
    }
    return passes;
}

// ---- The frames -------------------------------------------------------------

struct FrameRow {
    int index = 0;  // place in the input, from 0
    std::string name;
    bool used = false;
    bool estimated = false;  // its place comes from a model, not from its stars
    std::vector<std::string> reasons;  // why it was left out, codes
    double exposure = NAN;
    double fwhm = NAN, roundness = NAN, stars = NAN;
    double weight = NAN;  // g_eff: its weight in the result
};

struct FrameFacts {
    std::vector<FrameRow> frames;
    std::vector<int> blurred;  // places in `frames`
    bool known = false;        // which of them were used is known
    int total = 0, used = 0;
    double blurred_weight_share = NAN;
    double fwhm_median = NAN;  // of the used frames, single-frame measure
};

// The limits of the web interface's checks (docs of the plugin's checks).
constexpr double kLostShare = 0.1;
constexpr double kBlurredTimes = 1.5;
constexpr double kBlurredShare = 0.01;
/// From here on the single-frame measure is the size of its 21 px window, not the width of a star.
const double kFwhmUnsure = 0.95 * 2.0 * std::sqrt(2.0 * std::log(2.0)) * std::sqrt((21.0 * 21.0 - 1.0) / 12.0);

std::string file_name_of(const std::string& path) {
    return path.empty() ? std::string() : fs::path(path).filename().string();
}

FrameFacts frame_facts(const json& sampling, const json& reg, const json& gm, const json& plan, const json& manifest,
                       const std::vector<json>& events) {
    FrameFacts facts;
    auto list = [](const json& doc, const char* key) {
        return doc.is_object() && doc.contains(key) && doc.at(key).is_array() ? doc.at(key) : json::array();
    };
    const json sampled = list(sampling, "frames");
    const json metrics = list(gm, "metrics");
    const json entries = list(manifest, "entries");
    const size_t count = std::max({sampled.size(), metrics.size(), entries.size()});
    facts.frames.resize(count);
    for (size_t i = 0; i < count; ++i) {
        FrameRow& row = facts.frames[i];
        row.index = static_cast<int>(i);
        if (i < entries.size()) {
            row.name = file_name_of(json_string_or(entries[i], "path", ""));
            if (entries[i].contains("acquisition")) {
                row.exposure = json_number_or(entries[i]["acquisition"], "exposure_seconds", NAN);
            }
        }
        if (i < metrics.size()) {
            row.fwhm = json_number_or(metrics[i], "fwhm", NAN);
            row.roundness = json_number_or(metrics[i], "roundness", NAN);
            row.stars = json_number_or(metrics[i], "star_count", NAN);
            if (!(row.fwhm > 0.0)) row.fwhm = NAN;
            if (!(row.roundness > 0.0)) row.roundness = NAN;
        }
    }
    std::map<std::string, double> weights;
    if (plan.is_object() && plan.contains("quality_plan")) {
        for (const auto& one : list(plan.at("quality_plan"), "frames")) {
            weights[json_string_or(one, "frame_id", "")] = json_number_or(one, "g_eff", NAN);
        }
    }
    facts.known = !sampled.empty();
    for (size_t i = 0; i < sampled.size(); ++i) {
        const auto& one = sampled[i];
        const size_t at = static_cast<size_t>(json_number_or(one, "source_index", static_cast<double>(i)));
        if (at >= count) continue;
        FrameRow& row = facts.frames[at];
        row.used = json_bool_or(one, "valid", false);
        row.estimated = json_bool_or(one, "model_predicted", false);
        const auto weight = weights.find(json_string_or(one, "frame_id", ""));
        if (row.used && weight != weights.end()) row.weight = weight->second;
        if (!row.used) {
            row.reasons.push_back(row.estimated ? "estimate_off" : "unresolved");
        }
    }
    if (reg.is_object() && reg.contains("extra") && reg["extra"].is_object() && reg["extra"].contains("diag")) {
        for (const auto& one : list(reg["extra"]["diag"], "reg_rejected_frames")) {
            const double at = json_number_or(one, "frame_index", -1.0);
            if (at < 0.0 || at >= static_cast<double>(count)) continue;
            FrameRow& row = facts.frames[static_cast<size_t>(at)];
            if (row.name.empty()) row.name = json_string_or(one, "frame_name", "");
            if (row.used) continue;
            std::vector<std::string> reasons;
            for (const auto& reason : list(one, "reasons")) {
                if (reason.is_string()) reasons.push_back(reason.get<std::string>());
            }
            if (!reasons.empty()) row.reasons = reasons;
        }
    }
    facts.total = static_cast<int>(count);
    if (facts.total == 0) {
        for (const auto& ev : events) {
            if (json_string_or(ev, "type", "") == "run_start") {
                facts.total = static_cast<int>(json_number_or(ev, "frames_discovered", facts.total));
            }
            if (json_string_or(ev, "type", "") == "phase_end" && phase_name_from_event(ev) == "SCAN_INPUT") {
                facts.total = static_cast<int>(json_number_or(ev, "frames_scanned", facts.total));
            }
        }
    }
    std::vector<double> widths;
    for (const auto& row : facts.frames) {
        if (!row.used) continue;
        ++facts.used;
        if (std::isfinite(row.fwhm)) widths.push_back(row.fwhm);
    }
    facts.fwhm_median = median_of_values(widths);
    if (std::isfinite(facts.fwhm_median) && facts.fwhm_median < kFwhmUnsure) {
        const double limit = std::min(facts.fwhm_median * kBlurredTimes, kFwhmUnsure);
        double all = 0.0, blurred = 0.0;
        for (size_t i = 0; i < facts.frames.size(); ++i) {
            const auto& row = facts.frames[i];
            if (!row.used) continue;
            const bool is = std::isfinite(row.fwhm) && row.fwhm > limit;
            if (is) facts.blurred.push_back(static_cast<int>(i));
            if (std::isfinite(row.weight)) {
                all += row.weight;
                if (is) blurred += row.weight;
            }
        }
        if (all > 0.0) facts.blurred_weight_share = blurred / all;
    }
    return facts;
}

std::string frame_name(const FrameRow& row) {
    return row.name.empty() ? pipe("frame_number", {tr_int(row.index + 1)}) : raw_text(row.name);
}

std::string reasons_text(const std::vector<std::string>& codes) {
    std::string out;
    for (const auto& code : codes) {
        if (!out.empty()) out += ", ";
        out += known_text("reason", code, {"low_cc", "weak_global_chain_cc", "deep_chain_low_cc", "scale", "reflection",
                                           "shift_outlier", "orientation_trend", "isolated_half_turn",
                                           "disconnected_temporal_component", "estimate_off", "unresolved"});
    }
    return out;
}

// ---- The top -----------------------------------------------------------------

/// The finished picture, reduced and built into the page; empty if the run has none.
std::string result_picture_html(const fs::path& run_dir, const std::string& run_id) {
    for (const char* name : {"stacked_rgb_hms.fits", "stacked_rgb_pcc.fits", "stacked_rgb.fits", "stacked.fits"}) {
        const fs::path path = run_dir / "outputs" / name;
        std::error_code ec;
        if (!fs::is_regular_file(path, ec)) continue;
        try {
            const cv::Mat image = tile_compile::web::render_fits_preview(path, 1200);
            std::vector<unsigned char> bytes;
            if (!cv::imencode(".jpg", image, bytes, {cv::IMWRITE_JPEG_QUALITY, 85})) continue;
            return "<figure class=\"result\"><img alt=\"" + html_escape(run_id) + "\" src=\"data:image/jpeg;base64," +
                   tile_compile::ki::base64_kodiert(std::string(bytes.begin(), bytes.end())) + "\"/></figure>";
        } catch (const std::exception&) {
            continue;  // a file that can't be read leaves the report without its picture
        }
    }
    return "";
}

/// What the input says of the first frame: object, camera, date.
struct Acquisition {
    std::string object, camera, date;
};

Acquisition acquisition_of(const json& manifest) {
    Acquisition out;
    if (!manifest.is_object() || !manifest.contains("entries") || !manifest["entries"].is_array()) return out;
    for (const auto& entry : manifest["entries"]) {
        if (!entry.contains("acquisition") || !entry["acquisition"].is_object()) continue;
        const json& a = entry["acquisition"];
        if (out.object.empty()) out.object = json_string_or(a, "OBJECT", "");
        if (out.camera.empty()) out.camera = json_string_or(a, "INSTRUME", json_string_or(a, "TELESCOP", ""));
        const std::string date = json_string_or(a, "DATE-OBS", "");
        if (!date.empty() && (out.date.empty() || date < out.date)) out.date = date;
    }
    return out;
}

/// A value of the run's config (every default written out); NAN if it has none.
double config_number(const fs::path& run_dir, const std::vector<std::string>& keys) {
    const json doc = read_json_if_exists(run_dir / "artifacts" / "effective_config.json");
    try {
        YAML::Node node = YAML::Load(json_string_or(doc, "expanded_yaml", ""));
        for (const auto& key : keys) node.reset(node[key]);
        return node.as<double>();
    } catch (const std::exception&) {
        return NAN;
    }
}

/// The version of the picture the run took, and why, in plain words.
std::string chosen_version(const fs::path& run_dir, const json& fd) {
    const std::string name = json_string_or(fd, "selected_candidate", "");
    if (name.empty()) return tr("not_measured");
    auto width = [&](const char* candidate) {
        if (!fd.contains("validation") || !fd["validation"].contains(candidate)) return static_cast<double>(NAN);
        const json& one = fd["validation"][candidate];
        if (!one.contains("median_fwhm") || !json_bool_or(one["median_fwhm"], "applicable", false)) {
            return static_cast<double>(NAN);
        }
        return json_number_or(one["median_fwhm"], "value", NAN);
    };
    const double raw = width("drizzle_raw");
    const double multiband = width("drizzle_multiband");
    const double limit = config_number(run_dir, {"reconstruction", "multiband_validation", "fwhm_ratio_max"});
    const double ratio = raw > 0.0 ? multiband / raw : NAN;
    if (name == "drizzle_multiband") return pipe("chosen.multiband", {tr_num(ratio, 3)});
    if (name == "drizzle_uniform") return pipe("chosen.uniform", {raw_text(json_string_or(fd, "selection_reason", ""))});
    if (name == "drizzle_raw" && std::isfinite(ratio) && std::isfinite(limit) && ratio > limit) {
        return pipe("chosen.raw_not_sharper", {tr_num(ratio, 3), tr_num(limit, 2)});
    }
    if (name == "drizzle_raw" && !std::isfinite(ratio)) return pipe("chosen.raw_unmeasured");
    return raw_text(name + ": " + json_string_or(fd, "selection_reason", ""));
}

std::string compute_unit(const json& fd) {
    if (!fd.is_object() || !fd.contains("acceleration")) return tr("not_measured");
    const std::string backend = json_string_or(fd["acceleration"], "forward_drizzle_backend", "");
    if (backend.empty()) return tr("not_measured");
    if (backend.rfind("cuda", 0) == 0) return pipe("unit.cuda");
    if (backend.rfind("cpu", 0) == 0) {
        const std::string why = json_string_or(fd["acceleration"], "cuda_fallback_reason", "");
        if (why.empty()) return pipe("unit.cpu");
        return why.find("out of memory") != std::string::npos ? pipe("unit.cpu_memory")
                                                               : pipe("unit.cpu_fallback", {raw_text(why)});
    }
    return raw_text(backend);
}

/// The verdict in one sentence and the facts of the run; adds what stands out about the run and its frames.
std::string top_html(const fs::path& run_dir, const json& status, const std::vector<json>& events,
                     const std::vector<RunPass>& passes, const FrameFacts& facts, const json& manifest, const json& fd,
                     Findings& findings) {
    const std::string state = json_string_or(status, "status", "unknown");
    std::string broken_phase;
    if (status.contains("phases") && status["phases"].is_array()) {
        for (const auto& phase : status["phases"]) {
            const auto s = json_string_or(phase, "status", "");
            if (s == "error" || s == "failed" || s == "aborted") broken_phase = json_string_or(phase, "phase", "");
        }
    }
    const std::string where = broken_phase.empty() ? pipe("phase.unknown") : phase_text(broken_phase);
    std::vector<std::string> verdict;
    if (state == "completed") verdict.push_back(pipe("verdict.completed"));
    else if (state == "failed") verdict.push_back(pipe("verdict.failed", {where}));
    else if (state == "aborted") verdict.push_back(pipe("verdict.aborted", {where}));
    else if (state == "running") verdict.push_back(pipe("verdict.running"));
    else verdict.push_back(pipe("verdict.unknown"));
    if (state == "failed" || state == "aborted") {
        add_finding(findings, pipe("finding.unfinished", {where}), pipe("finding.unfinished_action"));
    }
    if (facts.known && facts.total > 0) {
        verdict.push_back(facts.used == facts.total ? pipe("verdict.all_frames", {tr_int(facts.total)})
                                                    : pipe("verdict.frames", {tr_int(facts.used), tr_int(facts.total)}));
    }
    if (passes.size() == 2) verdict.push_back(pipe("verdict.resumed_once"));
    else if (passes.size() == 3) verdict.push_back(pipe("verdict.resumed_twice"));
    else if (passes.size() > 3) verdict.push_back(pipe("verdict.resumed", {tr_int(static_cast<double>(passes.size() - 1))}));
    // The brightness a later resume stretched to, if it did.
    double first_bg = NAN, last_bg = NAN;
    for (const auto& ev : events) {
        if (json_string_or(ev, "type", "") != "phase_end" || !ev.contains("target_bg")) continue;
        last_bg = json_number_or(ev, "target_bg", NAN);
        if (!std::isfinite(first_bg)) first_bg = last_bg;
    }
    if (passes.size() > 1 && std::isfinite(last_bg) && std::fabs(last_bg - first_bg) > 1e-6) {
        verdict.push_back(pipe("verdict.brightness", {tr_num(last_bg, 3)}));
    }

    if (facts.known && facts.total > 0) {
        const double lost = static_cast<double>(facts.total - facts.used) / facts.total;
        if (lost > kLostShare) {
            add_finding(findings,
                        counted("finding.lost", facts.total - facts.used, {tr_int(facts.total - facts.used), tr_int(facts.total), percent_text(lost)}),
                        pipe("finding.lost_action"));
        }
    }
    if (std::isfinite(facts.blurred_weight_share) && facts.blurred_weight_share > kBlurredShare) {
        add_finding(findings,
                    counted("finding.blurred", static_cast<double>(facts.blurred.size()), {tr_int(static_cast<double>(facts.blurred.size())),
                                             percent_text(facts.blurred_weight_share)}),
                    pipe("finding.blurred_action"));
    }
    if (std::isfinite(facts.fwhm_median) && facts.fwhm_median >= kFwhmUnsure) {
        add_finding(findings, pipe("finding.no_width"), pipe("finding.no_width_action"));
    }

    const Acquisition taken = acquisition_of(manifest);
    auto or_missing = [](const std::string& value) { return value.empty() ? tr("not_measured") : raw_text(value); };
    // The exposure of the used frames, each with its own.
    double exposure = 0.0, shortest = INFINITY, longest = 0.0;
    int exposed = 0;
    for (const auto& row : facts.frames) {
        if (!row.used || !(row.exposure > 0.0)) continue;
        exposure += row.exposure;
        shortest = std::min(shortest, row.exposure);
        longest = std::max(longest, row.exposure);
        ++exposed;
    }
    std::string exposure_text = tr("not_measured");
    if (exposed > 0 && exposed == facts.used) {
        exposure_text = shortest == longest
            ? pipe("exposure.same", {tr_int(exposed), tr_num(shortest, shortest == std::floor(shortest) ? 0 : 1),
                                     duration_text(exposure)})
            : duration_text(exposure);
    }
    const double width = result_star_width(run_dir);
    std::string took = tr("not_measured");
    if (!passes.empty()) {
        const RunPass& first = passes.front();
        const double seconds = seconds_between(first.started, first.has_end ? first.ended : first.last);
        if (std::isfinite(seconds)) {
            took = duration_text(seconds);
            if (passes.size() > 1) took = pipe("took_first", {took});
        }
    }
    const NoteRows rows = {
        {pipe("fact.object"), or_missing(taken.object)},
        {pipe("fact.date"), taken.date.empty() ? tr("not_measured") : date_text(taken.date, false)},
        {pipe("fact.camera"), or_missing(taken.camera)},
        {pipe("fact.exposure"), exposure_text},
        {pipe("fact.star_width"), std::isfinite(width) ? pipe("px", {tr_num(width, 2)}) : tr("not_measured")},
        {pipe("fact.version"), chosen_version(run_dir, fd)},
        {pipe("fact.unit"), compute_unit(fd)},
        {pipe("fact.took"), took},
    };
    std::string sentence;
    for (const auto& part : verdict) sentence += (sentence.empty() ? "" : ", ") + part;
    return "<article class=\"card top\"><p class=\"verdict\"><strong>" + sentence + ".</strong></p>" + note_rows(rows) +
           "</article>";
}

// ---- The frames section -------------------------------------------------------

std::optional<ReportSection> gen_frames(const FrameFacts& facts) {
    if (facts.total <= 0) return std::nullopt;
    if (!facts.known) {
        return ReportSection{pipe("section.frames"), note_card(pipe("card.frames"), pipe("frames.unknown", {tr_int(facts.total)}), {}, "info")};
    }
    const int lost = facts.total - facts.used;
    const double share = static_cast<double>(lost) / facts.total;
    int estimated = 0;
    std::map<std::vector<std::string>, std::vector<const FrameRow*>> by_reason;
    std::vector<std::vector<std::string>> all;
    for (const auto& row : facts.frames) {
        if (row.used && row.estimated) ++estimated;
        if (row.used) continue;
        by_reason[row.reasons].push_back(&row);
        all.push_back({tr_int(row.index + 1), frame_name(row), reasons_text(row.reasons)});
    }
    NoteRows rows = {{pipe("frames.input"), tr_int(facts.total)}, {pipe("frames.used"), tr_int(facts.used)}};
    if (estimated > 0) rows.push_back({pipe("frames.estimated"), tr_int(estimated)});
    for (const auto& [reasons, frames] : by_reason) {
        std::string names = frame_name(*frames.front());
        for (size_t i = 1; i < frames.size() && i < 3; ++i) names += ", " + frame_name(*frames[i]);
        if (frames.size() > 3) names += ", …";
        rows.push_back({pipe("frames.left_out", {reasons_text(reasons)}), tr_int(static_cast<double>(frames.size())) + " (" + names + ")"});
    }
    const std::string sentence = lost == 0 ? pipe("frames.none_lost", {tr_int(facts.total)})
                                           : counted("frames.lost", lost, {tr_int(lost), percent_text(share)});
    std::string expert;
    if (!all.empty()) expert = table_html({pipe("col.number"), pipe("col.file"), pipe("col.reason")}, all);
    return ReportSection{pipe("section.frames"),
                         note_card(pipe("card.frames"), sentence, rows, share > kLostShare ? "warn" : "ok", expert)};
}

// ---- Calibration and sensor ---------------------------------------------------

std::optional<ReportSection> gen_calibration(const fs::path& run_dir, const std::vector<json>& events, Findings& findings) {
    json calibration = json::object();
    json linearity = json::object();
    for (const auto& ev : events) {
        if (json_string_or(ev, "type", "") == "phase_end" && phase_name_from_event(ev) == "SCAN_INPUT" &&
            ev.contains("calibration") && ev["calibration"].is_object()) {
            calibration = ev["calibration"];
        }
        if (json_string_or(ev, "type", "") == "phase_end" && phase_name_from_event(ev) == "SCAN_INPUT" &&
            ev.contains("linearity") && ev["linearity"].is_object()) {
            linearity = ev["linearity"];
        }
    }
    const json steps = calibration.contains("steps") && calibration["steps"].is_object() ? calibration["steps"] : json::object();
    const json cosmetic = read_json_if_exists(run_dir / "artifacts" / "cosmetic_correction.json");
    if (steps.empty() && !cosmetic.is_object()) return std::nullopt;
    auto step = [&](const char* name) {
        return steps.contains(name) && steps[name].is_object() ? steps[name] : json::object();
    };
    NoteRows rows;
    std::string expert;
    std::string status = "ok";
    if (!steps.empty()) {
        for (const char* name : {"bias", "dark", "flat"}) {
            rows.push_back({pipe(std::string("calibration.") + name),
                            pipe(json_bool_or(step(name), "enabled", false) ? "calibration.used" : "calibration.not_used")});
        }
    }
    const json dark = step("dark");
    if (dark.contains("scale") && dark["scale"].is_object()) {
        const json& scale = dark["scale"];
        const std::string result = json_string_or(scale, "status", "");
        if (result == "applied") {
            rows.push_back({pipe("calibration.dark_factor"),
                            pipe("calibration.dark_scaled", {tr_num(json_number_or(scale, "scale", NAN), 3)})});
        } else {
            const std::string why = known_text("dark", result, {"skipped_few_hot_pixels", "skipped_out_of_range"});
            rows.push_back({pipe("calibration.dark_factor"), pipe("calibration.dark_unscaled", {why})});
            add_finding(findings, pipe("finding.dark"), pipe("finding.dark_action"));
            status = "warn";
        }
    }
    const json pattern = step("sensor_pattern");
    if (!pattern.empty()) {
        if (!json_bool_or(pattern, "enabled", false)) {
            rows.push_back({pipe("calibration.pattern"), pipe("pattern.off")});
        } else {
            const json segments = pattern.contains("segments") && pattern["segments"].is_array() ? pattern["segments"] : json::array();
            int applied = 0;
            std::set<std::string> reasons;
            std::vector<std::vector<std::string>> table;
            auto reason = [&](const std::string& code) {
                return known_text("pattern", code, {"applied", "skipped_low_gain", "skipped_insufficient_frames",
                                                    "skipped_insufficient_motion", "none_applied"});
            };
            for (const auto& segment : segments) {
                const std::string code = json_string_or(segment, "status", "");
                if (code == "applied") ++applied;
                else reasons.insert(code);
                table.push_back({tr_int(json_number_or(segment, "first_frame", NAN) + 1), tr_int(json_number_or(segment, "last_frame", NAN) + 1),
                                 reason(code), tr_num(json_number_or(segment, "gain", NAN), 2)});
            }
            if (segments.empty()) reasons.insert(json_string_or(pattern, "status", ""));
            std::string why;
            for (const auto& code : reasons) why += (why.empty() ? "" : ", ") + reason(code);
            if (applied == 0) rows.push_back({pipe("calibration.pattern"), pipe("pattern.none", {why})});
            else if (reasons.empty()) rows.push_back({pipe("calibration.pattern"), pipe("pattern.all")});
            else rows.push_back({pipe("calibration.pattern"),
                                 pipe("pattern.some", {tr_int(applied), tr_int(static_cast<double>(segments.size())), why})});
            if (!table.empty()) {
                expert += table_html({pipe("col.from"), pipe("col.to"), pipe("col.reason"), pipe("col.gain")}, table);
            }
        }
    }
    if (cosmetic.is_object() && cosmetic.contains("totals")) {
        const json& totals = cosmetic["totals"];
        const double examined = json_number_or(totals, "examined", 0.0);
        const double changed = json_number_or(totals, "lowered", NAN) + json_number_or(totals, "raised", NAN);
        rows.push_back({pipe("calibration.cosmetic"),
                        examined > 0.0 ? pipe("calibration.cosmetic_share", {percent_text(changed / examined)}) : tr("not_measured")});
    }
    if (json_bool_or(linearity, "enabled", false)) {
        rows.push_back({pipe("calibration.linearity"),
                        pipe("calibration.linearity_value", {tr_int(json_number_or(linearity, "sampled_frames", NAN)),
                                                             tr_int(json_number_or(linearity, "failed_frames", NAN))})});
    }
    return ReportSection{pipe("section.calibration"),
                         note_card(pipe("card.calibration"), pipe("calibration.sentence"), rows, status, expert)};
}

// ---- Brightness and sky -------------------------------------------------------

std::optional<ReportSection> gen_brightness(const fs::path& run_dir, const json& norm) {
    if (!norm.is_object() || norm.empty()) return std::nullopt;
    const bool osc = json_string_or(norm, "mode", "MONO") == "OSC";
    std::map<std::string, std::vector<double>> background, factors;
    const std::vector<std::pair<std::string, std::string>> channels =
        osc ? std::vector<std::pair<std::string, std::string>>{{"R", "r"}, {"G", "g"}, {"B", "b"}}
            : std::vector<std::pair<std::string, std::string>>{{"L", "mono"}};
    NoteRows rows;
    for (const auto& [label, key] : channels) {
        auto values = json_double_array(norm.value("B_" + key, json::array()));
        const auto s = basic_stats(values);
        if (s.n > 0) {
            rows.push_back({pipe("sky." + label), pipe("sky.range", {tr_num(s.median, 2), tr_num(s.min, 2), tr_num(s.max, 2)})});
            background[label] = values;
        }
        auto scale = json_double_array(norm.value("P_" + key, json::array()));
        if (!scale.empty()) factors[label] = scale;
    }
    if (rows.empty()) return std::nullopt;
    const json matched = read_json_if_exists(run_dir / "artifacts" / "photometric_scale.json");
    if (matched.is_object()) {
        if (json_string_or(matched, "status", "") == "applied") {
            rows.push_back({pipe("stars.matching"), pipe("stars.applied", {tr_int(json_number_or(matched, "stars_detected", NAN))})});
        } else {
            rows.push_back({pipe("stars.matching"), pipe("stars.not_applied", {raw_text(json_string_or(matched, "reason", ""))})});
        }
    }
    std::string expert = chart_with_text(svg_multi_timeseries(background, pipe("chart.sky"), pipe("axis.level")), "chart.sky_text");
    if (!factors.empty()) {
        expert += chart_with_text(svg_multi_timeseries(factors, pipe("chart.factor"), pipe("axis.factor")), "chart.factor_text");
    }
    return ReportSection{pipe("section.brightness"), note_card(pipe("card.brightness"), pipe("sky.sentence"), rows, "ok", expert)};
}

// ---- Alignment ----------------------------------------------------------------

std::optional<ReportSection> gen_alignment(const json& reg, const FrameFacts& facts, const std::vector<json>& events) {
    if (!reg.is_object() || !reg.contains("warps") || !reg["warps"].is_array() || reg["warps"].empty()) return std::nullopt;
    double width = NAN, height = NAN;
    for (const auto& ev : events) {
        if (json_string_or(ev, "type", "") == "phase_end" && phase_name_from_event(ev) == "SCAN_INPUT") {
            width = json_number_or(ev, "image_width", width);
            height = json_number_or(ev, "image_height", height);
        }
    }
    const double cx = width / 2.0, cy = height / 2.0;
    std::vector<double> dx, dy, rotation, distance;
    int half_turned = 0;  // taken turned by 180 degrees, as after a meridian flip
    const auto& warps = reg["warps"];
    for (size_t i = 0; i < warps.size(); ++i) {
        // A frame that was left out has no alignment to show.
        if (facts.known && i < facts.frames.size() && !facts.frames[i].used) continue;
        const auto& w = warps[i];
        const double a00 = json_number_or(w, "a00", NAN), a01 = json_number_or(w, "a01", NAN);
        const double a10 = json_number_or(w, "a10", NAN), a11 = json_number_or(w, "a11", NAN);
        // How far the middle of the picture moves.
        const double x = a00 * cx + a01 * cy + json_number_or(w, "tx", NAN) - cx;
        const double y = a10 * cx + a11 * cy + json_number_or(w, "ty", NAN) - cy;
        dx.push_back(x);
        dy.push_back(y);
        distance.push_back(std::hypot(x, y));
        double angle = std::atan2(a01, a00) * 180.0 / 3.14159265358979323846;
        if (std::fabs(angle) > 90.0) {
            angle -= angle > 0.0 ? 180.0 : -180.0;
            ++half_turned;
        }
        rotation.push_back(angle);
    }
    // The star residuals are measured on the half-size picture the alignment works on.
    const double factor = json_number_or(reg, "scale", 1.0);
    std::vector<double> residual, residual_p90;
    if (reg.contains("star_residuals") && reg["star_residuals"].is_array()) {
        for (size_t i = 0; i < reg["star_residuals"].size(); ++i) {
            const auto& one = reg["star_residuals"][i];
            const bool shown = !(facts.known && i < facts.frames.size() && !facts.frames[i].used) &&
                               json_bool_or(one, "applicable", true);
            residual.push_back(shown ? json_number_or(one, "median_px", NAN) * factor : NAN);
            residual_p90.push_back(shown ? json_number_or(one, "p90_px", NAN) * factor : NAN);
        }
    }
    NoteRows rows;
    const double reference = json_number_or(reg, "ref_frame", -1.0);
    if (reference >= 0.0) {
        std::string name = tr_int(reference + 1);
        if (reference < static_cast<double>(facts.frames.size())) {
            const auto& row = facts.frames[static_cast<size_t>(reference)];
            if (!row.name.empty()) name = pipe("align.reference_named", {name, raw_text(row.name)});
        }
        rows.push_back({pipe("align.reference"), name});
    }
    const auto s_d = basic_stats(distance);
    const auto s_rot = basic_stats(rotation);
    if (s_d.n > 0 && std::isfinite(s_d.max)) rows.push_back({pipe("align.shift"), pipe("align.up_to_px", {tr_num(s_d.max, 0)})});
    if (s_rot.n > 0) {
        rows.push_back({pipe("align.rotation"), pipe("align.degrees", {tr_num(s_rot.min, 2), tr_num(s_rot.max, 2)})});
    }
    const auto s_res = basic_stats(residual);
    rows.push_back({pipe("align.residual"), s_res.n > 0 ? pipe("align.residual_value", {tr_num(s_res.median, 2), tr_num(s_res.max, 2)})
                                                        : tr("not_measured")});
    if (half_turned > 0) rows.push_back({pipe("align.half_turned"), counted("align.half_turned_value", half_turned, {tr_int(half_turned)})});
    if (reg.contains("dithering") && reg["dithering"].is_object() && json_bool_or(reg["dithering"], "enabled", false)) {
        const json& d = reg["dithering"];
        rows.push_back({pipe("align.dithering"),
                        pipe("align.dithering_value", {tr_int(json_number_or(d, "detected_count", NAN)),
                                                       tr_int(json_number_or(d, "total_frames", NAN)),
                                                       percent_text(json_number_or(d, "detected_fraction", NAN))})});
    }
    const json extra = reg.contains("extra") && reg["extra"].is_object() ? reg["extra"] : json::object();
    const json diag = extra.contains("diag") && extra["diag"].is_object() ? extra["diag"] : json::object();
    if (json_number_or(diag, "reg_meridian_flip_detected", 0.0) > 0.0) {
        rows.push_back({pipe("align.flip"), pipe("align.flip_found")});
    }
    if (diag.contains("reg_source_counts") && diag["reg_source_counts"].is_object()) {
        std::string ways;
        for (const auto& [code, n] : diag["reg_source_counts"].items()) {
            if (!n.is_number() || code == "reference") continue;
            ways += (ways.empty() ? "" : ", ") + tr_int(n.get<double>()) + " " +
                    known_text("way", code, {"direct_global", "sequential_refined", "sequential_rescue", "temporal_bridge",
                                             "model_blended", "model_predicted", "field_rotation_model", "unresolved"});
        }
        if (!ways.empty()) rows.push_back({pipe("align.ways"), ways});
    }
    std::string expert =
        chart_with_text(svg_multi_timeseries({{"x", dx}, {"y", dy}}, pipe("chart.shift"), pipe("axis.px")), "chart.shift_text") +
        chart_with_text(svg_timeseries(rotation, pipe("chart.rotation"), pipe("axis.degrees"), "#f87171"), "chart.rotation_text");
    if (s_res.n > 0) {
        expert += chart_with_text(svg_multi_timeseries({{pipe("series.median"), residual}, {pipe("series.p90"), residual_p90}},
                                                       pipe("chart.residual"), pipe("axis.px")),
                                  "chart.residual_text");
    }
    const auto cc = json_double_array(reg.value("cc", json::array()));
    if (!cc.empty()) expert += chart_with_text(svg_histogram(cc, pipe("chart.cc"), "CC", "#4ade80"), "chart.cc_text");
    return ReportSection{pipe("section.alignment"), note_card(pipe("card.alignment"), pipe("align.sentence"), rows, "ok", expert)};
}

// ---- The single frames --------------------------------------------------------

std::optional<ReportSection> gen_single_frames(const json& gm, const FrameFacts& facts) {
    if (!gm.is_object() || !gm.contains("metrics") || !gm["metrics"].is_array() || gm["metrics"].empty()) return std::nullopt;
    std::vector<double> background, noise, sky_gradient, fwhm, elongation, stars, weight;
    for (const auto& m : gm["metrics"]) {
        background.push_back(json_number_or(m, "background", NAN));
        noise.push_back(json_number_or(m, "noise", NAN));
        sky_gradient.push_back(json_number_or(m, "sky_gradient", NAN));
    }
    for (const auto& row : facts.frames) {
        fwhm.push_back(row.fwhm);
        // 1 = round: the longer of the widths in x and y over the shorter one.
        elongation.push_back(std::isfinite(row.roundness) ? std::max(row.roundness, 1.0 / row.roundness) : NAN);
        stars.push_back(row.stars);
        weight.push_back(row.weight);
    }
    auto number_row = [&](const char* key, const std::vector<double>& values, int precision) {
        const double median = median_of_values(values);
        return std::make_pair(pipe(key), std::isfinite(median) ? tr_num(median, precision) : tr("not_measured"));
    };
    NoteRows rows;
    rows.push_back({pipe("single.width"), std::isfinite(facts.fwhm_median) && facts.fwhm_median < kFwhmUnsure
                                              ? pipe("single.width_value", {tr_num(facts.fwhm_median, 1)})
                                              : tr("not_measured")});
    rows.push_back(number_row("single.elongation", elongation, 2));
    rows.push_back(number_row("single.stars", stars, 0));
    const auto s_w = basic_stats(weight);
    rows.push_back({pipe("single.weight"), s_w.n > 0 ? pipe("single.weight_value", {tr_num(s_w.min, 2), tr_num(s_w.median, 2), tr_num(s_w.max, 2)})
                                                      : tr("not_measured")});

    // The weakest used frames: those that weigh least in the result.
    std::vector<const FrameRow*> worst;
    for (const auto& row : facts.frames) {
        if (row.used && std::isfinite(row.weight)) worst.push_back(&row);
    }
    std::sort(worst.begin(), worst.end(), [](const FrameRow* a, const FrameRow* b) { return a->weight < b->weight; });
    if (worst.size() > 5) worst.resize(5);
    std::string expert;
    if (!worst.empty()) {
        std::vector<std::vector<std::string>> table;
        for (const FrameRow* row : worst) {
            std::vector<std::string> why;
            if (std::isfinite(row->fwhm) && row->fwhm > facts.fwhm_median * kBlurredTimes) why.push_back(pipe("why.blurred"));
            if (std::isfinite(row->stars) && row->stars < 0.5 * median_of_values(stars)) why.push_back(pipe("why.few_stars"));
            if (row->estimated) why.push_back(pipe("why.estimated"));
            std::string reason;
            for (const auto& one : why) reason += (reason.empty() ? "" : ", ") + one;
            table.push_back({frame_name(*row), tr_num(row->weight, 2), std::isfinite(row->fwhm) ? tr_num(row->fwhm, 1) : tr("not_measured"),
                             tr_int(row->stars), reason.empty() ? pipe("why.other") : reason});
        }
        expert += "<h4>" + pipe("single.worst") + "</h4>" +
                  table_html({pipe("col.file"), pipe("col.weight"), pipe("col.width"), pipe("col.stars"), pipe("col.reason")}, table);
    }
    expert += "<p>" + pipe("single.method") + "</p>";
    if (s_w.n > 0) expert += chart_with_text(svg_timeseries(weight, pipe("chart.weight"), pipe("axis.weight"), "#fbbf24"), "chart.weight_text");
    expert += chart_with_text(svg_timeseries(fwhm, pipe("chart.width"), pipe("axis.px"), "#c084fc"), "chart.width_text");
    expert += chart_with_text(svg_timeseries(elongation, pipe("chart.elongation"), pipe("axis.elongation"), "#22d3ee"), "chart.elongation_text");
    expert += chart_with_text(svg_timeseries(stars, pipe("chart.stars"), pipe("axis.stars"), "#fde047"), "chart.stars_text");
    expert += chart_with_text(svg_timeseries(background, pipe("chart.background"), pipe("axis.level")), "chart.background_text");
    expert += chart_with_text(svg_timeseries(noise, pipe("chart.noise"), pipe("axis.level"), "#f87171"), "chart.noise_text");
    expert += chart_with_text(svg_timeseries(sky_gradient, pipe("chart.gradient"), pipe("axis.share"), "#4ade80"), "chart.gradient_text");
    const bool blurred = std::isfinite(facts.blurred_weight_share) && facts.blurred_weight_share > kBlurredShare;
    return ReportSection{pipe("section.single"),
                         note_card(pipe("card.single"), blurred ? counted("single.blurred", static_cast<double>(facts.blurred.size()), {tr_int(static_cast<double>(facts.blurred.size()))})
                                                                : pipe("single.fine"),
                                   rows, blurred ? "warn" : "ok", expert)};
}

// ---- The course of the run (for experts) --------------------------------------

std::optional<ReportSection> gen_history(const fs::path& run_dir, const json& status, const json& artifacts,
                                         const std::vector<json>& events, const std::vector<RunPass>& passes) {
    std::ostringstream cards;
    std::string input_dir;
    for (const auto& ev : events) {
        if (json_string_or(ev, "type", "") == "run_start") input_dir = json_string_or(ev, "input_dir", input_dir);
    }
    NoteRows info = {
        {pipe("run.id"), raw_text(tile_compile::run_id_of_directory(run_dir))},
        {pipe("run.folder"), raw_text(run_dir.string())},
        {pipe("run.input"), input_dir.empty() ? tr("not_measured") : raw_text(input_dir)},
        {pipe("run.status"), status_text(json_string_or(status, "status", "unknown"))},
    };
    cards << make_plain_card_html(pipe("card.run"), note_rows(info));

    if (!passes.empty()) {
        std::vector<std::vector<std::string>> rows;
        for (size_t i = 0; i < passes.size(); ++i) {
            const RunPass& pass = passes[i];
            rows.push_back({i == 0 ? pipe("pass.first") : pipe("pass.resume", {phase_text(pass.resume_from)}),
                            date_text(pass.started, true),
                            duration_text(seconds_between(pass.started, pass.has_end ? pass.ended : pass.last)),
                            pass.has_end ? status_text(pass.end_status) : pipe("pass.no_end")});
        }
        cards << make_plain_card_html(pipe("card.passes"), table_html({pipe("col.pass"), pipe("col.start"), pipe("col.took"), pipe("col.end")}, rows));
    }

    // Each phase as it ran last: that is what made the result.
    std::vector<std::string> order;
    std::map<std::string, PhaseRun> last;
    for (const auto& pass : passes) {
        for (const auto& one : pass.phases) {
            if (!last.count(one.phase)) order.push_back(one.phase);
            last[one.phase] = one;
        }
    }
    if (!order.empty()) {
        std::vector<std::vector<std::string>> rows;
        std::vector<std::string> labels;
        std::vector<double> values;
        for (const auto& phase : order) {
            const PhaseRun& one = last[phase];
            rows.push_back({phase_text(phase) + " <code>" + raw_text(phase) + "</code>",
                            one.status.empty() ? pipe("pass.no_end") : status_text(one.status),
                            duration_text(one.seconds), one.reason.empty() ? std::string() : raw_text(one.reason)});
            if (std::isfinite(one.seconds)) {
                labels.push_back(phase_text(phase));
                values.push_back(one.seconds);
            }
        }
        std::string body = table_html({pipe("col.phase"), pipe("col.state"), pipe("col.took"), pipe("col.reason")}, rows);
        if (!labels.empty()) body += chart_with_text(svg_bar_horizontal(labels, values, pipe("chart.phases"), pipe("axis.seconds")), "chart.phases_text");
        cards << make_plain_card_html(pipe("card.phases"), body);
    }

    std::vector<std::pair<std::string, int>> warnings;
    for (const auto& ev : events) {
        if (json_string_or(ev, "type", "") != "warning") continue;
        const auto message = json_string_or(ev, "message", "");
        auto it = std::find_if(warnings.begin(), warnings.end(), [&](const auto& one) { return one.first == message; });
        if (it == warnings.end()) warnings.push_back({message, 1});
        else ++it->second;
    }
    if (!warnings.empty()) {
        std::string body = "<p class=\"muted\">" + pipe("warnings.text") + "</p><ul>";
        for (const auto& [message, n] : warnings) {
            body += "<li><code>" + raw_text(message) + "</code>" + (n > 1 ? " (" + tr_int(n) + "×)" : std::string()) + "</li>";
        }
        cards << make_plain_card_html(pipe("card.warnings"), body + "</ul>");
    }
    cards << make_plain_card_html(pipe("card.files"), render_artifacts_list(artifacts));
    if (!events.empty()) {
        std::string tail;
        const size_t start = events.size() > 24 ? events.size() - 24 : 0;
        for (size_t i = start; i < events.size(); ++i) tail += format_event_line(events[i]) + "\n";
        cards << make_plain_card_html(pipe("card.events"), "<pre class=\"log-tail\">" + raw_text(tail) + "</pre>");
    }
    ReportSection section{pipe("section.history"), cards.str()};
    section.expert = true;
    return section;
}

// ---- Phases that failed or were left out ---------------------------------------

/// A phase that failed or was broken off is shown to everyone, one that was left out on purpose to experts only.
std::optional<ReportSection> gen_phase_problems(const std::vector<RunPass>& passes, const json& status_now, const json& bge,
                                                bool failed) {
    std::map<std::string, PhaseRun> last;
    for (const auto& pass : passes) {
        for (const auto& one : pass.phases) last[one.phase] = one;
    }
    if (status_now.contains("phases") && status_now["phases"].is_array()) {
        for (const auto& phase : status_now["phases"]) {
            if (json_string_or(phase, "status", "") != "aborted") continue;
            const auto name = json_string_or(phase, "phase", "unknown");
            last[name] = {name, "aborted", "", NAN};
        }
    }
    std::ostringstream cards;
    for (const auto& [name, one] : last) {
        const bool broken = one.status == "error" || one.status == "failed" || one.status == "aborted";
        const bool skipped = one.status == "skipped";
        if (failed ? !broken : !skipped) continue;
        std::string reason = pipe(broken ? "problem.broken" : "problem.skipped");
        NoteRows rows = {{pipe("col.state"), status_text(one.status)}};
        if (!one.reason.empty()) {
            rows.push_back({pipe("col.reason"), known_text("why_phase", one.reason,
                                                           {"disabled", "existing_wcs", "surface_fit_failed", "auto_detect_no_gradient"}) +
                                                    " <code>" + raw_text(one.reason) + "</code>"});
        }
        std::string extra = name == "BGE" && bge.is_object() && bge.contains("channels") && !bge["channels"].empty() ? render_bge_phase_details(bge) : std::string();
        cards << note_card(phase_text(name), reason, rows, broken ? "bad" : "info", extra);
    }
    if (cards.str().empty()) return std::nullopt;
    ReportSection section{pipe(failed ? "section.problems" : "section.skipped"), cards.str()};
    section.expert = !failed;
    return section;
}
