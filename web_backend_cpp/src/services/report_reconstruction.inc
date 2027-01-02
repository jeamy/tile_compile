// The report from SAMPLING_GEOMETRY on: picture area, weight of the frames, putting together and chosen version, sky
// position, background, colours, denoising, brightness, annotation, compute unit, files. Included by
// report_generator.cpp inside its unnamed namespace. Texts: "rec.*" in report_<lang>.json.

/// What the run holds, read once for all sections.
struct ReconstructionInput {
    fs::path run_dir;
    const std::vector<json>& events;
    const json& global_metrics;
    const json& drizzle;
    const json& geometry;
    const json& sampling;
    const json& overlap;
    const json& weights;
    const json& acceleration;
    const json& bge;
    const json& luma_denoise;
    const json& chroma_denoise;
    YAML::Node config;       // config.yaml: what the last resume used
    YAML::Node run_config;   // what the pictures were put together with
};

double yaml_number(const YAML::Node& root, const std::vector<std::string>& path) {
    if (!root || !root.IsMap()) return NAN;
    YAML::Node node = YAML::Clone(root);
    for (const auto& key : path) {
        if (!node.IsMap() || !node[key]) return NAN;
        node.reset(node[key]);
    }
    try { return node.IsScalar() ? node.as<double>() : NAN; } catch (...) { return NAN; }
}

/// A limit of the run: from the config it was computed with, else from the whole one with its defaults.
double limit_of(const YAML::Node& first, const YAML::Node& second, const std::vector<std::string>& path) {
    const double own = yaml_number(first, path);
    return std::isfinite(own) ? own : yaml_number(second, path);
}

YAML::Node yaml_or_empty(const std::string& text) {
    try { return YAML::Load(text); } catch (...) { return YAML::Node(); }
}

/// NAN when it isn't there: a missing value is not measured, never 0.
double number_at(const json& object, const char* key) {
    if (!object.is_object() || !object.contains(key) || !object[key].is_number()) return NAN;
    return object[key].get<double>();
}

json object_at(const json& object, const char* key) {
    return object.is_object() && object.contains(key) && object[key].is_object() ? object[key] : json::object();
}

std::string safe_text(const json& object, const char* key) {
    const std::string text = json_string_or(object, key, "");
    return text.empty() ? tr("not_told") : tr("raw", {html_escape(text)});
}

std::string yes_no(bool value) { return tr(value ? "yes" : "no"); }

/// A share of 1 in percent.
std::string percent(double share, int prec = 1) {
    return std::isfinite(share) ? tr("percent", {tr_num(share * 100.0, prec)}) : tr("not_measured");
}

std::string with_unit(double value, int prec, const std::string& unit_key) {
    return std::isfinite(value) ? tr(unit_key, {tr_num(value, prec)}) : tr("not_measured");
}

/// Small values keep their first digits: 0.000012 instead of 0.0.
std::string fine_number(double value) {
    if (!std::isfinite(value)) return tr("not_measured");
    const double size = std::fabs(value);
    int prec = 3;
    if (size > 0.0 && size < 0.1) prec = std::min(12, 1 + static_cast<int>(std::ceil(-std::log10(size))));
    else if (size >= 100.0) prec = 1;
    return tr_num(value, prec);
}

/// How a phase ended last. A resume runs phases again, so the log may hold several ends.
struct LastEnd {
    json event = json::object();
    int ends = 0;
    bool broken_off = false;  // started again after this end, without a new one
    bool outdated = false;    // an earlier phase ran again since
    bool there() const { return !event.empty(); }
    std::string status() const { return json_string_or(event, "status", "ok"); }
};

LastEnd last_end(const std::vector<json>& events, const std::string& phase) {
    LastEnd out;
    const auto order_of = [](const std::string& name) {
        const auto& order = FORWARD_DRIZZLE_PHASE_ORDER;
        const auto at = std::find(order.begin(), order.end(), name);
        return at == order.end() ? -1 : static_cast<int>(at - order.begin());
    };
    const int own = order_of(phase);
    for (const auto& event : events) {
        const std::string type = json_string_or(event, "type", "");
        if (type != "phase_start" && type != "phase_end") continue;
        const std::string name = phase_name_from_event(event);
        if (name == phase) {
            if (type == "phase_end") {
                out.event = event;
                ++out.ends;
                out.broken_off = false;
                out.outdated = false;
            } else if (out.there()) {
                out.broken_off = true;
            }
        } else if (type == "phase_start" && out.there() && own >= 0) {
            const int other = order_of(name);
            if (other >= 0 && other < own) out.outdated = true;
        }
    }
    return out;
}

/// Rows that say how often a phase ran and whether its figures still fit the run.
void add_resume_rows(NoteRows& rows, const LastEnd& end) {
    if (end.ends > 1) rows.push_back({tr("rec.run_again"), tr("rec.run_again_value", {tr_int(end.ends)})});
    if (end.broken_off) rows.push_back({tr("rec.note"), tr("rec.broken_off")});
    else if (end.outdated) rows.push_back({tr("rec.note"), tr("rec.outdated")});
}

/// The sentence for a phase that was left out or failed, by its reason.
std::string reason_sentence(const std::string& group, const json& event) {
    static const std::map<std::string, std::string> known = {
        {"astro/disabled", "rec.astro.disabled"},
        {"astro/existing_wcs", "rec.astro.existing"},
        {"astro/astap_not_found", "rec.astro.no_astap"},
        {"astro/solve_failed", "rec.astro.failed"},
        {"astro/solve_failed_existing_wcs", "rec.astro.failed_existing"},
        {"bge/disabled", "rec.bge.disabled"},
        {"bge/auto_detect_no_gradient", "rec.bge.no_gradient"},
        {"bge/auto_detect_no_blocks", "rec.bge.no_blocks"},
        {"pcc/disabled", "rec.pcc.disabled"},
        {"pcc/no_wcs", "rec.pcc.no_wcs"},
        {"pcc/no_catalog_stars", "rec.pcc.no_stars"},
        {"pcc/fit_failed", "rec.pcc.failed"},
        {"hms/hms_disabled", "rec.hms.disabled"},
        {"hms/disabled", "rec.hms.disabled"},
        {"hms/pcc_not_successful", "rec.hms.no_pcc"},
    };
    const std::string reason = json_string_or(event, "reason", "");
    const auto at = known.find(group + "/" + reason);
    if (at != known.end()) return tr(at->second);
    const std::string told = json_string_or(event, "error", reason);
    return told.empty() ? tr("rec.no_reason") : tr("rec.other_reason", {raw_text(told)});
}

size_t channel_count(const ReconstructionInput& in) {
    const json per_channel = object_at(object_at(in.geometry, "coverage_gate"), "supported_fraction");
    if (!per_channel.empty()) return per_channel.size();
    return json_string_or(in.sampling, "color_mode", "OSC") == "MONO" ? 1 : 3;
}

/// How many frames the run put together, and how many it had. NAN when not told.
std::pair<double, double> used_frames(const ReconstructionInput& in) {
    if (!in.sampling.is_object() || !in.sampling.contains("frames") || !in.sampling["frames"].is_array()) return {NAN, NAN};
    double used = 0.0;
    for (const auto& frame : in.sampling["frames"]) used += json_bool_or(frame, "valid", false) ? 1.0 : 0.0;
    return {used, static_cast<double>(in.sampling["frames"].size())};
}

// ---- Picture area ------------------------------------------------------------------------------------------------

std::optional<ReportSection> rec_area(const ReconstructionInput& in, Findings& findings) {
    const json gate = object_at(in.geometry, "coverage_gate");
    if (in.sampling.empty() && gate.empty()) return std::nullopt;
    const json shape = object_at(in.drizzle, "geometry");
    double width = number_at(shape, "reconstruction_width");
    double height = number_at(shape, "reconstruction_height");
    if (!std::isfinite(width) || !std::isfinite(height)) {
        width = number_at(in.sampling, "canvas_width_native");
        height = number_at(in.sampling, "canvas_height_native");
    }
    // Counted in the raster it was computed in, finer than the result: the share is what can be read.
    const double overlap_all = number_at(in.overlap, "width") * number_at(in.overlap, "height");
    const double common = number_at(in.overlap, "analysis_pixels") / overlap_all;
    const double channels = static_cast<double>(channel_count(in));
    const double filled = number_at(in.drizzle, "pixels_supported") / (channels * width * height);
    const auto [used, total] = used_frames(in);

    const bool have_gate = !gate.empty();
    const bool passed = json_bool_or(gate, "passed", false);
    const double valid = number_at(gate, "valid_frames");
    const double floor = limit_of(in.run_config, in.config, {"reconstruction", "coverage_gate", "min_channel_n_eff_floor"});
    const double part = limit_of(in.run_config, in.config, {"reconstruction", "coverage_gate", "min_channel_n_eff_fraction"});
    const double least = std::max(floor, part * valid);

    NoteRows rows = {{tr("rec.area.size"), tr("rec.area.size_value", {tr_int(width), tr_int(height)})}};
    if (std::isfinite(filled)) rows.push_back({tr("rec.area.filled"), percent(filled)});
    if (std::isfinite(common)) rows.push_back({tr("rec.area.common"), percent(common)});
    if (std::isfinite(used)) rows.push_back({tr("rec.area.frames"), tr("rec.of", {tr_int(used), tr_int(total)})});
    const double density = number_at(gate, "min_channel_n_eff_p10");
    if (have_gate) {
        rows.push_back({tr("rec.area.density"),
                        std::isfinite(least) ? tr("rec.area.density_value", {tr_num(density, 1), tr_num(least, 1)})
                                             : tr_num(density, 1)});
    }

    std::string status = "ok";
    std::string sentence;
    if (!have_gate) {
        status = "info";
        sentence = tr("rec.area.not_reached");
    } else if (passed) {
        sentence = tr("rec.area.good");
    } else {
        status = "bad";
        sentence = tr("rec.area.gate_failed");
        add_finding(findings, tr("rec.area.gate_failed"), tr("rec.area.gate_action"));
    }

    NoteRows deep;
    if (gate.contains("violations") && gate["violations"].is_array()) {
        for (const auto& violation : gate["violations"])
            if (violation.is_string()) deep.push_back({tr("rec.area.violation"), raw_text(violation.get<std::string>())});
    }
    const json supported = object_at(gate, "supported_fraction");
    const json density_by = object_at(gate, "geometric_uniform_neff_p10");
    for (const auto& [name, value] : supported.items()) {
        deep.push_back({tr("rec.area.channel", {html_escape(name)}),
                        tr("rec.area.channel_value", {percent(value.is_number() ? value.get<double>() : NAN, 2),
                                                      tr_num(number_at(density_by, name.c_str()), 1)})});
    }
    // The plan is drawn up before the finer raster is set, so its internal_scale does not count.
    double fine = number_at(in.geometry, "internal_scale");
    if (!std::isfinite(fine)) fine = number_at(shape, "internal_scale");
    const double hole = number_at(gate, "largest_internal_hole_area_px");
    if (have_gate) deep.push_back({tr("rec.area.hole"), with_unit(hole, 0, "unit.px")});
    if (std::isfinite(fine)) deep.push_back({tr("rec.area.fine"), tr("unit.times", {tr_num(fine, 0)})});
    const double out_scale = number_at(shape, "output_scale");
    if (std::isfinite(out_scale)) deep.push_back({tr("rec.area.output"), tr("unit.times", {tr_num(out_scale, 0)})});
    const json& drop = !shape.empty() ? shape : in.geometry;
    if (!json_string_or(drop, "kernel", "").empty())
        deep.push_back({tr("rec.area.kernel"), safe_text(drop, "kernel") + ", pixfrac " + tr_num(number_at(drop, "pixfrac"), 2)});
    if (!in.sampling.empty()) {
        deep.push_back({tr("rec.area.source"), tr("rec.area.size_value", {tr_int(number_at(in.sampling, "source_width")),
                                                                          tr_int(number_at(in.sampling, "source_height"))})});
        deep.push_back({tr("rec.area.colour"), json_string_or(in.sampling, "color_mode", "") == "MONO"
                                                   ? tr("rec.area.mono")
                                                   : tr("rec.area.osc", {safe_text(in.sampling, "bayer_pattern")})});
        int local = 0;
        for (const auto& frame : in.sampling.value("frames", json::array()))
            local += json_bool_or(frame, "valid", false) && json_bool_or(frame, "has_smooth_local_model", false) ? 1 : 0;
        deep.push_back({tr("rec.area.local"), tr_int(local)});
        deep.push_back({tr("rec.area.plan"), raw_text(json_string_or(in.sampling, "plan_hash", "-").substr(0, 16))});
    }
    return ReportSection{tr("rec.area.title"), note_card("", sentence, rows, status, note_rows(deep))};
}

// ---- Weight of the frames ----------------------------------------------------------------------------------------

/// Names of the lights by their number, as the run found them.
std::vector<std::string> light_names(const fs::path& run_dir) {
    const json provenance = read_json_if_exists(run_dir / "artifacts" / "run_provenance.json");
    std::vector<std::string> names;
    const json manifest = object_at(provenance, "input_manifest");
    if (!manifest.contains("entries") || !manifest["entries"].is_array()) return names;
    for (const auto& entry : manifest["entries"])
        names.push_back(fs::path(json_string_or(entry, "path", "")).filename().string());
    return names;
}

/// The widest star a cut-out of 21 x 21 px can show; close to it the value says nothing of the star.
double fwhm_unsure() { return 0.95 * 2.0 * std::sqrt(2.0 * std::log(2.0)) * std::sqrt((21.0 * 21.0 - 1.0) / 12.0); }

std::string weight_text(double weight) { return weight >= 0.1 ? tr_num(weight, 2) : fine_number(weight); }

std::optional<ReportSection> rec_weights(const ReconstructionInput& in, Findings& findings) {
    const json plan = object_at(in.weights, "quality_plan");
    if (!plan.contains("frames") || !plan["frames"].is_array() || plan["frames"].empty()) return std::nullopt;
    const json& weighed = plan["frames"];
    const json sampled = in.sampling.is_object() ? in.sampling.value("frames", json::array()) : json::array();
    const json metrics = in.global_metrics.is_object() ? in.global_metrics.value("metrics", json::array()) : json::array();
    const bool same_sampled = sampled.size() == weighed.size();
    const bool same_metrics = metrics.size() == weighed.size();
    const auto names = light_names(in.run_dir);

    struct Frame { size_t index; double weight, quality, aligned, predicted, fwhm, stars, sky; };
    std::vector<Frame> frames;
    for (size_t i = 0; i < weighed.size(); ++i) {
        // Frames left out stand in the plan with weight 0. They are no weak frames, they take no part.
        if (same_sampled ? !json_bool_or(sampled[i], "valid", false) : !(number_at(weighed[i], "g_eff") > 0.0)) continue;
        Frame frame{i, number_at(weighed[i], "g_eff"), number_at(weighed[i], "g_quality"),
                    number_at(weighed[i], "registration_residual_factor"),
                    number_at(weighed[i], "model_prediction_factor"), NAN, NAN, NAN};
        if (same_metrics) {
            frame.fwhm = number_at(metrics[i], "fwhm");
            frame.stars = number_at(metrics[i], "star_count");
            frame.sky = number_at(metrics[i], "background");
        }
        if (std::isfinite(frame.weight)) frames.push_back(frame);
    }
    if (frames.empty()) return std::nullopt;

    auto column = [&](double Frame::*member) {
        std::vector<double> values;
        for (const auto& frame : frames) if (std::isfinite(frame.*member)) values.push_back(frame.*member);
        return values;
    };
    const auto weight = basic_stats(column(&Frame::weight));
    const auto quality = basic_stats(column(&Frame::quality));
    const auto fwhm = basic_stats(column(&Frame::fwhm));
    const auto stars = basic_stats(column(&Frame::stars));
    const auto sky = basic_stats(column(&Frame::sky));
    double sum = 0.0, sum_blurred = 0.0, lowered_sum = 0.0, lowered_least = NAN;
    int lowered = 0, predicted = 0, blurred = 0;
    const double blurred_above = fwhm.n > 0 ? std::min(1.5 * fwhm.median, fwhm_unsure()) : NAN;
    for (const auto& frame : frames) {
        sum += frame.weight;
        if (frame.aligned < 0.999) {
            ++lowered;
            lowered_sum += frame.aligned;
            lowered_least = std::isfinite(lowered_least) ? std::min(lowered_least, frame.aligned) : frame.aligned;
        }
        if (frame.predicted < 0.999) ++predicted;
        if (frame.fwhm > blurred_above) { ++blurred; sum_blurred += frame.weight; }
    }
    const double n = static_cast<double>(frames.size());
    const double blurred_share = fwhm.n > 0 && sum > 0.0 ? sum_blurred / sum : NAN;

    NoteRows rows = {
        {tr("rec.weight.frames"), tr_int(n)},
        {tr("rec.weight.typical"), tr_num(weight.median, 2)},
        {tr("rec.weight.range"), tr("rec.weight.range_value", {weight_text(weight.min), weight_text(weight.max)})},
        {tr("rec.weight.lowered"), lowered > 0 ? tr(lowered == 1 ? "rec.weight.lowered_one" : "rec.weight.lowered_value", {tr_int(lowered), percent(1.0 - lowered_sum / lowered, 0),
                                                                                percent(1.0 - lowered_least, 0)})
                                               : tr("none")},
    };
    if (predicted > 0) rows.push_back({tr("rec.weight.predicted"), tr_int(predicted)});
    if (std::isfinite(blurred_share))
        rows.push_back({tr("rec.weight.blurred"), blurred > 0 ? tr("rec.weight.blurred_value", {tr_int(blurred), percent(blurred_share, 1)}) : tr("none")});

    // Same limit as the check in the web interface: one percent of the weight.
    const bool stands_out = blurred_share > 0.01;
    const std::string sentence = stands_out ? tr(blurred == 1 ? "rec.weight.blurred_one" : "rec.weight.blurred_found", {tr_int(blurred), percent(blurred_share, 1)})
                                            : tr("rec.weight.good", {tr_int(n)});

    std::vector<Frame> worst = frames;
    std::stable_sort(worst.begin(), worst.end(), [](const Frame& a, const Frame& b) { return a.weight < b.weight; });
    if (worst.size() > 5) worst.resize(5);
    std::vector<std::vector<std::string>> lines;
    for (const auto& frame : worst) {
        std::vector<std::string> why;
        if (frame.fwhm > blurred_above) why.push_back(tr("rec.why.blurred", {tr_num(frame.fwhm, 1), tr_num(fwhm.median, 1)}));
        if (stars.n > 0 && frame.stars < 0.5 * stars.median)
            why.push_back(tr("rec.why.few_stars", {tr_int(frame.stars), tr_int(stars.median)}));
        if (sky.n > 0 && sky.median > 0.0 && frame.sky > 1.5 * sky.median)
            why.push_back(tr("rec.why.bright_sky", {tr_num(frame.sky / sky.median, 1)}));
        if (frame.aligned < 0.999) why.push_back(tr("rec.why.aligned", {percent(1.0 - frame.aligned, 0)}));
        if (frame.predicted < 0.999) why.push_back(tr("rec.why.predicted"));
        if (why.empty()) why.push_back(tr("rec.why.quality"));
        std::string text;
        for (size_t i = 0; i < why.size(); ++i) text += (i ? "; " : "") + why[i];
        const std::string name = names.size() == weighed.size() && !names[frame.index].empty()
            ? raw_text(names[frame.index]) : tr("rec.weight.number", {tr_int(static_cast<double>(frame.index + 1))});
        lines.push_back({name, weight_text(frame.weight), text});
    }

    const ChartBlock chart = {svg_histogram(column(&Frame::weight), tr("rec.weight.chart"), tr("rec.weight.axis"), "#fbbf24"), ""};
    std::string deep = make_chart_row(chart);
    if (weight.n >= 20) deep += "<p class=\"muted\">" + tr("rec.weight.cut", {weight_text(weight.min), weight_text(weight.max)}) + "</p>";
    deep += note_rows({
        {tr("rec.weight.quality"), tr("rec.weight.quality_value", {tr_num(quality.median, 3), fine_number(quality.min), tr_num(quality.max, 3)})},
        {tr("rec.weight.formula"), tr("rec.weight.formula_value")},
        {tr("rec.weight.plan"), raw_text(json_string_or(plan, "plan_hash", "-").substr(0, 16))},
    });
    std::string cards = note_card("", sentence, rows, stands_out ? "warn" : "ok", deep);
    cards += note_card(tr("rec.weight.worst"), tr("rec.weight.worst_text"), {}, "ok");
    // The table stands in the card, not folded away.
    const size_t end = cards.rfind("</article>");
    cards.insert(end, table_html({tr("rec.weight.file"), tr("rec.weight.weight"), tr("rec.weight.why")}, lines));
    return ReportSection{tr("rec.weight.title"), cards};
}

// ---- Putting together, chosen version ------------------------------------------------------------------------------

std::string version_name(const std::string& id) {
    if (id == "drizzle_raw") return tr("version.raw");
    if (id == "drizzle_multiband") return tr("version.multiband");
    if (id == "drizzle_uniform") return tr("version.uniform");
    return id.empty() ? tr("not_told") : raw_text(id);
}

/// A measure of a version. NAN when the runner could not measure it.
double version_value(const json& validation, const char* version, const char* metric) {
    const json held = object_at(object_at(validation, version), metric);
    return json_bool_or(held, "applicable", false) ? number_at(held, "value") : NAN;
}

/// Why this version, in plain words, from the runner's sentence and the run's figures.
std::string choice_sentence(const json& drizzle, double ratio, double limit) {
    const std::string reason = json_string_or(drizzle, "selection_reason", "");
    const auto has = [&](const char* part) { return reason.find(part) != std::string::npos; };
    if (json_string_or(drizzle, "selected_candidate", "") == "drizzle_multiband") {
        return std::isfinite(ratio) ? tr("rec.choice.multiband", {percent(1.0 - ratio, 1)}) : tr("rec.choice.multiband_plain");
    }
    if (has("raw rejected")) {
        if (has("background_rms regression")) return tr("rec.choice.uniform_noise");
        if (has("seam_score regression")) return tr("rec.choice.uniform_edge");
        if (has("not applicable") || has("not measurable")) return tr("rec.choice.uniform_unmeasured");
        return tr("rec.choice.uniform_broken");
    }
    if (has("median FWHM improvement")) {
        if (!std::isfinite(ratio) || !std::isfinite(limit)) return tr("rec.choice.raw_small_plain");
        return ratio < 1.0 ? tr("rec.choice.raw_small", {percent(1.0 - ratio, 2), percent(1.0 - limit, 0)})
                           : tr("rec.choice.raw_none", {percent(1.0 - limit, 0)});
    }
    if (has("median FWHM not applicable") || has("p90 FWHM not applicable")) {
        const json validation = object_at(drizzle, "validation");
        if (number_at(validation, "stars_multiband_effective") == 0.0)
            return tr("rec.choice.raw_no_effect", {tr_int(number_at(validation, "stars_total"))});
        return tr("rec.choice.raw_few_stars", {tr_int(number_at(validation, "multiband_star_sample_count")),
                                               tr_int(number_at(validation, "stars_total"))});
    }
    if (has("not applicable") || has("not measurable")) return tr("rec.choice.raw_unmeasured");
    if (has("p90 FWHM regression")) return tr("rec.choice.raw_worse", {tr("metric.p90_fwhm")});
    if (has("tail regression")) return tr("rec.choice.raw_worse", {tr("metric.tail")});
    if (has("elongation regression")) return tr("rec.choice.raw_worse", {tr("metric.elongation")});
    if (has("background_rms regression")) return tr("rec.choice.raw_worse", {tr("metric.background_rms")});
    if (has("seam_score regression")) return tr("rec.choice.raw_worse", {tr("metric.seam_score")});
    return reason.empty() ? tr("rec.no_reason") : tr("rec.other_reason", {raw_text(reason)});
}

/// What FORWARD_DRIZZLE was computed on. Empty when the run didn't tell.
std::string drizzle_backend(const ReconstructionInput& in) {
    std::string backend = json_string_or(object_at(in.drizzle, "acceleration"), "forward_drizzle_backend", "");
    if (backend.empty()) backend = json_string_or(last_end(in.events, "FORWARD_DRIZZLE").event, "acceleration_backend", "");
    return backend;
}

std::optional<ReportSection> rec_versions(const ReconstructionInput& in, Findings& findings) {
    const LastEnd end = last_end(in.events, "FORWARD_DRIZZLE");
    if (in.drizzle.empty() && !end.there()) return std::nullopt;
    const json validation = object_at(in.drizzle, "validation");
    const std::string chosen = json_string_or(in.drizzle, "selected_candidate", "");
    const auto limit = [&](const char* key) {
        return limit_of(in.run_config, in.config, {"reconstruction", "multiband_validation", key});
    };
    const double raw_width = version_value(validation, "drizzle_raw", "median_fwhm");
    const double fine_width = version_value(validation, "drizzle_multiband", "median_fwhm");
    const double ratio = raw_width > 0.0 ? fine_width / raw_width : NAN;
    const double width = result_star_width(in.run_dir);
    const double elongation = version_value(validation, chosen.c_str(), "elongation");

    std::string status = "ok";
    std::string sentence;
    NoteRows rows;
    if (chosen.empty()) {
        status = "info";
        sentence = tr("rec.choice.not_reached");
    } else {
        sentence = choice_sentence(in.drizzle, ratio, limit("fwhm_ratio_max"));
        rows.push_back({tr("rec.choice.chosen"), version_name(chosen)});
        if (chosen == "drizzle_uniform") {
            status = "warn";
            add_finding(findings, sentence, tr("rec.choice.uniform_action"));
        }
    }
    rows.push_back({tr("rec.choice.width"), with_unit(width, 2, "unit.px")});
    rows.push_back({tr("rec.choice.elongation"), tr_num(elongation, 2)});
    const double kept = number_at(end.event, "v2_full_frame_accepted");
    const double refused = number_at(end.event, "v2_full_frame_rejected");
    if (std::isfinite(kept + refused)) rows.push_back({tr("rec.choice.refused"), percent(kept + refused > 0.0 ? refused / (kept + refused) : NAN, 2)});
    add_resume_rows(rows, end);

    std::string deep;
    if (!validation.empty()) {
        struct Gate { const char* metric; const char* limit; const char* against; int prec; };
        static const std::array<Gate, 6> gates = {{
            {"median_fwhm", "fwhm_ratio_max", "drizzle_raw", 3}, {"p90_fwhm", "p90_fwhm_ratio_max", "drizzle_raw", 3},
            {"tail", "tail_ratio_max", "drizzle_raw", 3}, {"elongation", "elongation_ratio_max", "drizzle_raw", 3},
            {"background_rms", "background_rms_ratio_max", "drizzle_uniform", 4},
            {"seam_score", "seam_ratio_max", "drizzle_uniform", 3}}};
        std::vector<std::vector<std::string>> lines;
        for (const auto& gate : gates) {
            const double uniform = version_value(validation, "drizzle_uniform", gate.metric);
            const double raw = version_value(validation, "drizzle_raw", gate.metric);
            const double multiband = version_value(validation, "drizzle_multiband", gate.metric);
            const double base = version_value(validation, gate.against, gate.metric);
            const double against = base > 0.0 ? multiband / base : NAN;
            const double most = limit(gate.limit);
            lines.push_back({tr(std::string("metric.") + gate.metric),
                             // Uniform's star width is never measured: it is the yardstick for noise and edge alone.
                             std::isfinite(uniform) ? tr_num(uniform, gate.prec) : std::string("&ndash;"),
                             tr_num(raw, gate.prec), tr_num(multiband, gate.prec), tr_num(against, 4),
                             std::isfinite(most) ? tr("rec.choice.at_most", {tr_num(most, 2)}) : tr("not_told"),
                             !std::isfinite(against) || !std::isfinite(most) ? std::string("&ndash;") : yes_no(against <= most)});
        }
        deep += "<h4>" + tr("rec.choice.table") + "</h4><p class=\"muted\">" + tr("rec.choice.table_text") + "</p>" +
                table_html({tr("rec.choice.metric"), tr("version.uniform"), tr("version.raw"), tr("version.multiband"),
                            tr("rec.choice.ratio"), tr("rec.choice.limit"), tr("rec.choice.met")}, lines);
        deep += note_rows({{tr("rec.choice.stars"), tr("rec.choice.stars_value", {tr_int(number_at(validation, "stars_multiband_effective")),
                                                                                tr_int(number_at(validation, "stars_total"))})},
                           {tr("rec.choice.runner_reason"), safe_text(in.drizzle, "selection_reason")}});
    }
    if (in.drizzle.contains("alpha_confidence_summary") && in.drizzle["alpha_confidence_summary"].is_array() &&
        !in.drizzle["alpha_confidence_summary"].empty()) {
        std::vector<std::vector<std::string>> lines;
        for (const auto& band : in.drizzle["alpha_confidence_summary"]) {
            const double number = number_at(band, "band");
            lines.push_back({tr_int(number + 1.0), percent(number_at(band, "mean_alpha_on_support"), 1),
                             percent(number_at(band, "alpha_below_one_fraction"), 1)});
        }
        deep += "<h4>" + tr("rec.alpha.title") + "</h4><p class=\"muted\">" + tr("rec.alpha.text") + "</p>" +
                table_html({tr("rec.alpha.band"), tr("rec.alpha.mean"), tr("rec.alpha.below")}, lines);
    }
    NoteRows more;
    if (std::isfinite(number_at(end.event, "v2_bimodal_veto_pixels")))
        more.push_back({tr("rec.choice.veto"), tr_int(number_at(end.event, "v2_bimodal_veto_pixels"))});
    const json fusion = object_at(object_at(in.drizzle, "forward_drizzle_v2"), "fusion");
    if (std::isfinite(number_at(fusion, "alpha_near_zero_fraction")))
        more.push_back({tr("rec.alpha.none"), percent(number_at(fusion, "alpha_near_zero_fraction"), 4)});
    if (std::isfinite(number_at(fusion, "read_amplification")))
        more.push_back({tr("rec.choice.read"), tr("unit.times", {tr_num(number_at(fusion, "read_amplification"), 2)})});
    const json space = object_at(in.drizzle, "flux_space");
    if (!space.empty()) more.push_back({tr("rec.choice.luma"), safe_text(space, "luma_definition")});
    deep += note_rows(more);
    return ReportSection{tr("rec.choice.title"), note_card("", sentence, rows, status, deep)};
}

// ---- Sky position ------------------------------------------------------------------------------------------------

/// Degrees as hours or degrees, minutes, seconds.
std::string sexagesimal(double degrees, bool hours) {
    if (!std::isfinite(degrees)) return tr("not_measured");
    const double whole = std::fabs(hours ? degrees / 15.0 : degrees);
    long long seconds = std::llround(whole * 3600.0);
    if (hours) seconds %= 24 * 3600;
    std::ostringstream out;
    if (!hours) out << (degrees < 0.0 ? "&minus;" : "+");
    out << seconds / 3600 << (hours ? " h " : "&deg; ") << std::setw(2) << std::setfill('0') << seconds / 60 % 60
        << (hours ? " min " : "&prime; ") << std::setw(2) << std::setfill('0') << seconds % 60 << (hours ? " s" : "&Prime;");
    return tr("raw", {out.str()});
}

std::optional<ReportSection> rec_sky(const ReconstructionInput& in, Findings& findings) {
    const LastEnd end = last_end(in.events, "ASTROMETRY");
    if (!end.there()) return std::nullopt;
    const json& event = end.event;
    NoteRows rows;
    std::string sentence;
    std::string status = "ok";
    std::string deep;
    const double scale = number_at(event, "pixel_scale_arcsec");
    if (end.status() == "ok") {
        const std::string solver = json_string_or(event, "solver", "");
        sentence = tr("rec.astro.good");
        rows.push_back({tr("rec.astro.centre"), tr("rec.astro.centre_value", {sexagesimal(number_at(event, "ra"), true),
                                                                              sexagesimal(number_at(event, "dec"), false)})});
        rows.push_back({tr("rec.astro.scale"), with_unit(scale, 2, "unit.arcsec_px")});
        const json shape = object_at(in.drizzle, "geometry");
        const double wide = number_at(shape, "reconstruction_width") * scale / 3600.0;
        const double high = number_at(shape, "reconstruction_height") * scale / 3600.0;
        if (std::isfinite(wide) && std::isfinite(high))
            rows.push_back({tr("rec.astro.field"), tr("rec.astro.field_value", {tr_num(wide, 2), tr_num(high, 2)})});
        rows.push_back({tr("rec.astro.rotation"), with_unit(number_at(event, "rotation_deg"), 1, "unit.degrees")});
        NoteRows more = {{tr("rec.astro.solver"), solver.empty() ? tr("not_told") : raw_text(solver)},
                         {tr("rec.astro.degrees"), tr_num(number_at(event, "ra"), 5) + " / " + tr_num(number_at(event, "dec"), 5)}};
        // Only the local Gaia way counts these stars; with ASTAP they stand at 0 and mean nothing.
        if (number_at(event, "local_gaia_image_stars") > 0.0)
            more.push_back({tr("rec.astro.gaia"), tr("rec.of", {tr_int(number_at(event, "local_gaia_inlier_stars")),
                                                               tr_int(number_at(event, "local_gaia_image_stars"))})});
        deep = note_rows(more);
    } else {
        sentence = reason_sentence("astro", event);
        const std::string reason = json_string_or(event, "reason", "");
        status = end.status() != "skipped" ? "bad" : (reason == "disabled" || reason == "existing_wcs") ? "info" : "warn";
        if (status != "info") add_finding(findings, sentence, tr("rec.astro.action"));
    }
    add_resume_rows(rows, end);
    return ReportSection{tr("rec.astro.title"), note_card("", sentence, rows, status, deep)};
}

// ---- Background --------------------------------------------------------------------------------------------------

std::optional<ReportSection> rec_background(const ReconstructionInput& in, Findings& findings) {
    const LastEnd end = last_end(in.events, "BGE");
    if (!end.there() && in.bge.empty()) return std::nullopt;
    const json& bge = in.bge;
    const json detect = object_at(bge, "auto_detect");
    const std::string method = json_string_or(bge, "bge_method", json_string_or(bge, "method", ""));
    const bool success = end.there() ? end.status() == "ok" : json_bool_or(bge, "success", false);
    std::string reason = json_string_or(end.event, "reason", json_string_or(bge, "failure_reason", ""));
    if (method == "none" && !success) reason = "disabled";
    // Only the way "auto" measures the gradient. Elsewhere the 0 in the file is no measurement.
    const bool detected = method == "auto" && reason != "auto_detect_no_blocks";
    const double strength = detected ? number_at(detect, "gradient_strength") : NAN;
    const double threshold = number_at(detect, "gradient_threshold");

    NoteRows rows;
    if (std::isfinite(strength))
        rows.push_back({tr("rec.bge.strength"), tr("rec.bge.strength_value", {percent(strength, 1), percent(threshold, 0)})});
    std::string sentence;
    std::string status = "ok";
    const json channels = bge.is_object() ? bge.value("channels", json::array()) : json::array();
    int applied = 0;
    for (const auto& channel : channels) applied += json_bool_or(channel, "applied", false) ? 1 : 0;
    if (success) {
        sentence = std::isfinite(strength) ? tr("rec.bge.done", {percent(strength, 1)}) : tr("rec.bge.done_plain");
        if (!channels.empty())
            rows.push_back({tr("rec.bge.applied"), tr("rec.of", {tr_int(applied), tr_int(static_cast<double>(channels.size()))})});
        if (applied < static_cast<int>(channels.size())) {
            status = "warn";
            add_finding(findings, tr("rec.bge.partly"), tr("rec.bge.action"));
        }
    } else if (reason == "auto_detect_no_gradient" || reason == "disabled") {
        status = reason == "disabled" ? "info" : "ok";
        sentence = reason_sentence("bge", {{"reason", reason}});
    } else {
        status = "warn";
        sentence = tr("rec.bge.failed", {raw_text(reason.empty() ? "-" : reason)});
        add_finding(findings, sentence, tr("rec.bge.action"));
    }
    add_resume_rows(rows, end);

    std::string deep;
    std::vector<std::vector<std::string>> lines;
    for (const auto& channel : channels) {
        const double points = number_at(channel, "tile_samples_total");
        const std::string guard = json_string_or(channel, "guard_reason", "");
        lines.push_back({html_escape(json_string_or(channel, "channel", "?")), yes_no(json_bool_or(channel, "applied", false)),
                         fine_number(number_at(channel, "mean_shift")),
                         // Spread about the mean: a common offset says nothing of how well the surface fits.
                         fine_number(number_at(object_at(channel, "residual_stats"), "std")),
                         points > 0.0 ? tr("rec.of", {tr_int(number_at(channel, "tile_samples_valid")), tr_int(points)}) : tr("not_measured"),
                         guard.empty() ? std::string("&ndash;") : raw_text(guard)});
    }
    if (!lines.empty()) {
        deep += table_html({tr("rec.bge.channel"), tr("rec.bge.used"), tr("rec.bge.shift"), tr("rec.bge.rest"),
                            tr("rec.bge.points"), tr("rec.bge.guard")}, lines) +
                "<p class=\"muted\">" + tr("rec.bge.table_text") + "</p>";
    }
    NoteRows more;
    if (!method.empty()) more.push_back({tr("rec.bge.method"), raw_text(method)});
    if (number_at(detect, "extended_source_blocks") > 0.0)
        more.push_back({tr("rec.bge.objects"), percent(number_at(detect, "extended_source_excluded_fraction"), 1)});
    const json tuned = object_at(bge, "autotune");
    // Without a trial the best one is a default, not a result.
    if (number_at(tuned, "evals_performed") > 0.0) {
        const json best = object_at(tuned, "best");
        more.push_back({tr("rec.bge.tuned"), tr("rec.bge.tuned_value", {safe_text(best, "fit_method"), tr_int(number_at(tuned, "evals_performed")),
                                                                       fine_number(number_at(best, "cv_rms"))})});
    }
    const json fallback = object_at(bge, "safety_fallback");
    if (json_bool_or(fallback, "triggered", false)) more.push_back({tr("rec.bge.fallback"), safe_text(fallback, "reason")});
    deep += note_rows(more);
    return ReportSection{tr("rec.bge.title"), note_card("", sentence, rows, status, deep)};
}

// ---- Colours ------------------------------------------------------------------------------------------------------

std::optional<ReportSection> rec_colours(const ReconstructionInput& in, Findings& findings) {
    const LastEnd end = last_end(in.events, "PCC");
    if (!end.there()) return std::nullopt;
    const json& event = end.event;
    const double used = number_at(event, "stars_used");
    const double matched = number_at(event, "stars_matched");
    const double rest = number_at(event, "residual_rms");
    const double least = limit_of(in.config, in.run_config, {"pcc", "min_stars"});
    const double most = limit_of(in.config, in.run_config, {"pcc", "max_residual_rms"});
    const std::string reason = json_string_or(event, "reason", "");
    NoteRows rows;
    std::string sentence;
    std::string status = "ok";
    if (end.status() == "ok") {
        const bool beyond = rest > most || used < least;
        sentence = tr(beyond ? "rec.pcc.beyond" : "rec.pcc.good", {tr_int(used)});
        if (beyond) {
            status = "warn";
            add_finding(findings, sentence, tr("rec.pcc.action"));
        }
    } else {
        sentence = reason_sentence("pcc", event);
        status = reason == "disabled" ? "info" : end.status() == "skipped" ? "warn" : "bad";
        if (status != "info") add_finding(findings, sentence, tr("rec.pcc.action"));
    }
    if (std::isfinite(used))
        rows.push_back({tr("rec.pcc.stars"), std::isfinite(least) ? tr("rec.pcc.stars_value", {tr_int(used), tr_int(matched), tr_int(least)})
                                                                  : tr("rec.of", {tr_int(used), tr_int(matched)})});
    if (std::isfinite(rest))
        rows.push_back({tr("rec.pcc.rest"), std::isfinite(most) ? tr("rec.pcc.rest_value", {tr_num(rest, 3), tr_num(most, 2)}) : tr_num(rest, 3)});
    std::vector<double> gains;
    if (event.contains("matrix") && event["matrix"].is_array() && event["matrix"].size() == 3) {
        for (size_t i = 0; i < 3; ++i) {
            const json& line = event["matrix"][i];
            if (line.is_array() && line.size() == 3 && line[i].is_number()) gains.push_back(line[i].get<double>());
        }
    }
    if (gains.size() == 3)
        rows.push_back({tr("rec.pcc.gains"), tr("rec.pcc.gains_value", {tr_num(gains[0], 2), tr_num(gains[1], 2), tr_num(gains[2], 2)})});
    const double spread = number_at(event, "condition_number");
    const double cap = number_at(event, "k_max");
    if (spread >= 0.9999 * cap) rows.push_back({tr("rec.note"), tr("rec.pcc.capped", {tr_num(cap, 1)})});
    add_resume_rows(rows, end);

    NoteRows deep = {{tr("rec.pcc.source"), safe_text(event, "source")}};
    if (std::isfinite(spread)) deep.push_back({tr("rec.pcc.spread"), tr_num(spread, 2)});
    const json bright = object_at(event, "saturation");
    if (!bright.empty())
        deep.push_back({tr("rec.pcc.bright"), tr("rec.pcc.bright_value", {tr_int(number_at(bright, "stars_rejected")), safe_text(bright, "rule")})});
    if (std::isfinite(number_at(event, "aperture_radius_px")))
        deep.push_back({tr("rec.pcc.aperture"), tr("rec.pcc.aperture_value", {tr_num(number_at(event, "aperture_radius_px"), 1),
                                                                            tr_num(number_at(event, "annulus_inner_px"), 1),
                                                                            tr_num(number_at(event, "annulus_outer_px"), 1)})});
    if (json_string_or(event, "highlight_protection", "") == "applied")
        deep.push_back({tr("rec.pcc.highlights"), tr_int(number_at(event, "highlight_pixels"))});
    if (std::isfinite(number_at(event, "isolated_chroma_speckles_corrected")))
        deep.push_back({tr("rec.pcc.speckles"), tr_int(number_at(event, "isolated_chroma_speckles_corrected"))});
    return ReportSection{tr("rec.pcc.title"), note_card("", sentence, rows, status, note_rows(deep))};
}

// ---- Denoising ----------------------------------------------------------------------------------------------------

/// A resume adds its passes to the file, so the last one of each stage counts.
std::vector<json> last_passes(const json& document) {
    std::vector<json> out;
    if (!document.is_object() || document.empty()) return out;
    const json passes = document.contains("passes") && document["passes"].is_array() ? document["passes"] : json::array({document});
    for (const auto& pass : passes) {
        if (!pass.is_object()) continue;
        const std::string stage = json_string_or(pass, "stage", "");
        const auto same = std::find_if(out.begin(), out.end(), [&](const json& one) { return json_string_or(one, "stage", "") == stage; });
        if (same != out.end()) *same = pass;
        else out.push_back(pass);
    }
    return out;
}

std::optional<ReportSection> rec_denoise(const ReconstructionInput& in, Findings& findings) {
    const auto luma = last_passes(in.luma_denoise);
    const auto chroma = last_passes(in.chroma_denoise);
    if (luma.empty() && chroma.empty()) {
        if (!last_end(in.events, "HYPERMETRIC_STRETCH").there()) return std::nullopt;
        return ReportSection{tr("rec.noise.title"), note_card("", tr("rec.noise.off"), {}, "info")};
    }
    std::vector<std::vector<std::string>> lines;
    NoteRows rows;
    bool any = false;
    bool rejected = false;
    const auto stage_name = [](const json& pass) {
        const std::string stage = json_string_or(pass, "stage", "");
        if (stage == "post_stack_linear") return tr("rec.noise.before");
        if (stage == "post_pcc") return tr("rec.noise.after");
        return stage.empty() ? tr("not_told") : raw_text(stage);
    };
    const auto add = [&](const std::string& kind, const json& pass, const char* sigma) {
        const bool applied = json_bool_or(pass, "applied", false);
        any = any || applied;
        std::string note = "&ndash;";
        const std::string skip = json_string_or(pass, "skip_reason", "");
        if (skip == "chroma_noise_below_threshold") note = tr("rec.noise.below");
        else if (!skip.empty()) note = raw_text(skip);
        if (json_bool_or(pass, "guard_rejected", false)) {
            rejected = true;
            note = tr("rec.noise.rejected", {safe_text(pass, "guard_reason")});
        }
        rows.push_back({kind + ", " + stage_name(pass), applied ? tr("rec.noise.smoothed", {percent(number_at(pass, "mean_denoise_fraction"), 0)})
                                                               : tr("rec.noise.not_applied")});
        lines.push_back({kind, stage_name(pass), fine_number(number_at(pass, sigma)),
                         percent(number_at(pass, "combined_protected_fraction"), 1), percent(number_at(pass, "mean_denoise_fraction"), 1), note});
    };
    for (const auto& pass : luma) {
        add(tr("rec.noise.luma"), pass, "input_luma_sigma");
        if (number_at(pass, "matched_stars") > 0.0)
            rows.push_back({tr("rec.noise.width"), tr("rec.noise.width_value", {tr_num(number_at(pass, "fwhm_before"), 2), tr_num(number_at(pass, "fwhm_after"), 2),
                                                                              tr_int(number_at(pass, "matched_stars"))})});
    }
    // Where the noise is measured from the coverage, the edge is guarded on its own.
    NoteRows more;
    for (const auto& pass : luma) {
        const std::string source = json_string_or(pass, "noise_source_used", "");
        if (source.empty() || source == "global") continue;
        more.push_back({tr("rec.noise.source"), raw_text(source)});
        more.push_back({tr("rec.noise.thin"), percent(number_at(pass, "low_support_fraction"), 1)});
        if (std::isfinite(number_at(pass, "guard_band_px"))) more.push_back({tr("rec.noise.band"), with_unit(number_at(pass, "guard_band_px"), 0, "unit.px")});
        const std::string edge = json_string_or(pass, "edge_guard_reason", "");
        if (!edge.empty()) more.push_back({tr("rec.noise.edge"), raw_text(edge)});
    }
    for (const auto& pass : chroma) add(tr("rec.noise.chroma"), pass, "input_chroma_sigma");
    if (rejected) add_finding(findings, tr("rec.noise.guard"), tr("rec.noise.action"));
    const std::string sentence = tr(rejected ? "rec.noise.guard" : any ? "rec.noise.done" : "rec.noise.nothing");
    return ReportSection{tr("rec.noise.title"),
                         note_card("", sentence, rows, rejected ? "warn" : any ? "ok" : "info",
                                   table_html({tr("rec.noise.kind"), tr("rec.noise.stage"), tr("rec.noise.sigma"),
                                               tr("rec.noise.protected"), tr("rec.noise.mean"), tr("rec.note")}, lines) + note_rows(more))};
}

// ---- Brightness, stars of the result ----------------------------------------------------------------------------------

/// A share given in percent by the runner. A few pixels are not none.
std::string clipped(double value) {
    if (!std::isfinite(value)) return tr("not_measured");
    if (value <= 0.0) return tr("none");
    return tr("percent", {value < 0.001 ? tr("rec.hms.below") : tr_num(value, 3)});
}

std::optional<ReportSection> rec_result(const ReconstructionInput& in, Findings& findings) {
    const LastEnd end = last_end(in.events, "HYPERMETRIC_STRETCH");
    const double width = result_star_width(in.run_dir);
    if (!end.there() && !std::isfinite(width)) return std::nullopt;
    std::string cards;
    const json quality = object_at(read_json_if_exists(in.run_dir / "artifacts" / "image_quality.json"), "star_profiles");
    if (std::isfinite(width)) {
        const double scale = number_at(last_end(in.events, "ASTROMETRY").event, "pixel_scale_arcsec");
        NoteRows rows = {{tr("rec.choice.width"), std::isfinite(scale) ? tr("rec.result.width_value", {tr_num(width, 2), tr_num(width * scale, 1)})
                                                                       : with_unit(width, 2, "unit.px")},
                         {tr("rec.result.range"), tr("rec.result.range_value", {tr_num(number_at(quality, "halfmax_p25_px"), 2), tr_num(number_at(quality, "halfmax_p75_px"), 2)})},
                         {tr("rec.result.stars"), tr_int(number_at(quality, "sample_size"))}};
        NoteRows deep = {{tr("rec.result.method"), tr("rec.result.method_value")},
                         {tr("rec.result.moment"), with_unit(number_at(quality, "moment_fwhm_px"), 2, "unit.px")},
                         {tr("rec.result.choice"), with_unit(version_value(object_at(in.drizzle, "validation"),
                                                             json_string_or(in.drizzle, "selected_candidate", "").c_str(), "median_fwhm"), 2, "unit.px")}};
        const json shape = read_json_if_exists(in.run_dir / "artifacts" / "pi_post_run_star_shape.json");
        if (json_string_or(shape, "status", "") == "measured")
            deep.push_back({tr("rec.result.stretched"), tr("rec.result.stretched_value", {tr_num(number_at(shape, "median_ratio"), 2), tr_int(number_at(shape, "matched_stars"))})});
        cards += note_card(tr("rec.result.title"), tr("rec.result.text", {tr_num(width, 2)}), rows, "ok", note_rows(deep));
    }
    if (end.there()) {
        const json& event = end.event;
        NoteRows rows;
        NoteRows deep;
        std::string sentence;
        std::string status = "ok";
        if (end.status() == "ok") {
            const double target = number_at(event, "target_bg");
            const double black = number_at(event, "black_clip_percent");
            const double white = number_at(event, "white_clip_percent");
            sentence = tr("rec.hms.good", {tr_num(target, 3)});
            rows = {{tr("rec.hms.target"), tr_num(target, 3)},
                    {tr("rec.hms.strength"), tr_num(number_at(event, "log_d"), 2)},
                    {tr("rec.hms.white"), clipped(white)},
                    {tr("rec.hms.black"), clipped(black)}};
            const json cast = object_at(event, "color_cast_correction");
            if (json_bool_or(cast, "applied", false))
                rows.push_back({tr("rec.hms.cast"), tr("rec.hms.cast_value", {tr_num(number_at(cast, "ratio_before"), 2), tr_num(number_at(cast, "ratio_after"), 2)})});
            const std::string shrink = json_string_or(event, "local_noise_shrink", "");
            if (!shrink.empty() && shrink != "off") {
                rows.push_back({tr("rec.hms.shrink"), yes_no(shrink == "applied")});
                if (shrink != "applied") rows.push_back({tr("rec.note"), raw_text(shrink)});
            }
            const std::string profile = json_string_or(event, "profile", "");
            const Acquisition taken = acquisition_of(object_at(read_json_if_exists(in.run_dir / "artifacts" / "run_provenance.json"), "input_manifest"));
            const double frame_width = number_at(in.sampling, "source_width"), frame_height = number_at(in.sampling, "source_height");
            if (const auto misfit = camera_misfit(profile, taken.camera, frame_width, frame_height)) {
                const std::string said = misfit->by_size
                    ? tr("rec.hms.profile_size", {raw_text(profile), tr_int(frame_width), tr_int(frame_height)})
                    : tr("rec.hms.profile_name", {raw_text(profile), raw_text(taken.camera)});
                // The picture hardly changes with it: a note, nothing that stands out.
                rows.push_back({tr("rec.note"), said + " " + tr(misfit->by_size ? "rec.hms.profile_any" : "rec.hms.profile_action", {raw_text(misfit->better)})});
            }
            deep = {{tr("rec.hms.profile"), safe_text(event, "profile")},
                    {tr("rec.hms.anchor"), fine_number(number_at(event, "anchor"))},
                    {tr("rec.hms.pressure"), tr_num(number_at(event, "star_pressure"), 2)},
                    {tr("rec.hms.input"), safe_text(event, "input_stage")}};
            const std::string support = json_string_or(event, "support_source", "");
            if (!support.empty() && support != "disabled") {
                deep.push_back({tr("rec.noise.source"), raw_text(support)});
                deep.push_back({tr("rec.noise.thin"), percent(number_at(event, "low_support_pixel_fraction"), 1)});
            }
        } else {
            sentence = reason_sentence("hms", event);
            const std::string reason = json_string_or(event, "reason", "");
            status = reason == "disabled" || reason == "hms_disabled" ? "info" : end.status() == "skipped" ? "warn" : "bad";
            if (status != "info") add_finding(findings, sentence, tr("rec.hms.action"));
        }
        add_resume_rows(rows, end);
        if (end.ends > 1) {
            std::vector<std::vector<std::string>> lines;
            for (const auto& other : in.events) {
                if (json_string_or(other, "type", "") != "phase_end" || phase_name_from_event(other) != "HYPERMETRIC_STRETCH") continue;
                lines.push_back({raw_text(json_string_or(other, "ts", "-").substr(0, 16)), tr_num(number_at(other, "target_bg"), 3), tr_num(number_at(other, "log_d"), 2)});
            }
            cards += note_card(tr("rec.hms.title"), sentence, rows, status,
                               table_html({tr("rec.hms.when"), tr("rec.hms.target"), tr("rec.hms.strength")}, lines) + note_rows(deep));
        } else {
            cards += note_card(tr("rec.hms.title"), sentence, rows, status, note_rows(deep));
        }

        const json labels = object_at(event, "annotation");
        const std::string told = json_string_or(labels, "status", "");
        if (told == "ok") {
            const double faint = number_at(labels, "faintest_verified_mag");
            const bool capped = json_bool_or(labels, "limit_capped_by_catalog", false);
            cards += note_card(
                tr("rec.label.title"), tr("rec.label.good"),
                {{tr("rec.label.faintest"), tr(capped ? "rec.label.faintest_capped" : "rec.label.faintest_value", {tr_num(faint, 1)})},
                 {tr("rec.label.found"), tr("rec.of", {tr_int(number_at(labels, "stars_verified")), tr_int(number_at(labels, "gaia_stars"))})},
                 {tr("rec.label.objects"), tr_int(number_at(labels, "objects"))}},
                "ok",
                note_rows({{tr("rec.label.position"), with_unit(number_at(labels, "position_rms_px"), 2, "unit.px")},
                           {tr("rec.label.zero"), tr("rec.label.zero_value", {tr_num(number_at(labels, "zero_point"), 2), tr_num(number_at(labels, "zero_point_scatter"), 2)})}}));
        } else if (!told.empty() && told != "disabled") {
            cards += note_card(tr("rec.label.title"), tr("rec.label.failed", {raw_text(json_string_or(labels, "reason", told))}), {}, "info");
        }
    }
    return ReportSection{tr("rec.result.section"), cards};
}

// ---- Compute unit, files -------------------------------------------------------------------------------------------

std::string bytes_text(double bytes) {
    const double mib = bytes / 1024.0 / 1024.0;
    if (mib < 0.1) return with_unit(bytes / 1024.0, 1, "unit.kib");
    return mib < 1024.0 ? with_unit(mib, 2, "unit.mib") : with_unit(mib / 1024.0, 1, "unit.gib");
}

/// How many files the run holds and how large they are, folder by folder.
std::string files_card(const json& artifacts) {
    if (!artifacts.is_array() || artifacts.empty()) return "";
    struct Folder { int files = 0; double bytes = 0.0; std::vector<std::vector<std::string>> lines; };
    std::map<std::string, Folder> folders;
    double bytes = 0.0;
    int count = 0;
    for (const auto& item : artifacts) {
        const fs::path path = json_string_or(item, "path", "");
        const double size = json_number_or(item, "size", NAN);
        Folder& folder = folders[path.parent_path().generic_string()];
        ++folder.files;
        ++count;
        if (std::isfinite(size)) { folder.bytes += size; bytes += size; }
        folder.lines.push_back({raw_text(path.generic_string()), bytes_text(size)});
    }
    std::vector<std::vector<std::string>> sums;
    std::vector<std::vector<std::string>> lines;
    for (auto& [name, folder] : folders) {
        sums.push_back({name.empty() ? tr("rec.files.run") : raw_text(name + "/"), tr_int(folder.files), bytes_text(folder.bytes)});
        // A folder with hundreds of frames tells nothing by their names.
        if (folder.files > 60) continue;
        std::sort(folder.lines.begin(), folder.lines.end());
        lines.insert(lines.end(), folder.lines.begin(), folder.lines.end());
    }
    return note_card(tr("rec.files.title"), tr("rec.files.text", {tr_int(count), bytes_text(bytes)}), {}, "ok",
                       table_html({tr("rec.files.folder"), tr("rec.files.count"), tr("rec.files.size")}, sums) +
                           table_html({tr("rec.files.file"), tr("rec.files.size")}, lines));
}

std::optional<ReportSection> rec_machine(const ReconstructionInput& in, Findings& findings) {
    const std::string backend = drizzle_backend(in);
    const json resources = object_at(in.drizzle, "resources");
    const json work = object_at(in.drizzle, "throughput");
    const json machine = object_at(in.drizzle, "runtime_environment");
    const json hardware = object_at(machine, "hardware");
    const LastEnd end = last_end(in.events, "FORWARD_DRIZZLE");
    std::string cards;
    if (!backend.empty()) {
        // What was chosen at the start (acceleration_context.json) is a plan. What was computed on stands in the drizzle's file.
        const bool card = backend.rfind("cuda", 0) == 0;
        std::string lost = json_string_or(object_at(in.drizzle, "acceleration"), "cuda_fallback_reason", "");
        if (lost.empty()) lost = json_string_or(end.event, "cuda_fallback_reason", "");
        NoteRows rows = {{tr("rec.machine.unit"), card ? tr("rec.machine.card") : tr("rec.machine.cpu")}};
        std::string sentence = tr(card ? "rec.machine.on_card" : "rec.machine.on_cpu");
        std::string status = "ok";
        if (!card && !lost.empty()) {
            const bool memory = lost.find("out of memory") != std::string::npos;
            sentence = memory ? tr("rec.machine.no_memory") : tr("rec.machine.fell_back");
            status = "warn";
            add_finding(findings, sentence, tr(memory ? "rec.machine.memory_action" : "rec.machine.back_action"));
        }
        const double seconds = number_at(work, "forward_drizzle_wall_seconds");
        if (std::isfinite(seconds)) rows.push_back({tr("rec.machine.time"), tr("rec.machine.minutes", {tr_num(seconds / 60.0, 1)})});
        const double peak = number_at(resources, "rss_process_peak_kib");
        rows.push_back({tr("rec.machine.memory"), with_unit(peak / 1024.0 / 1024.0, 1, "unit.gib")});

        NoteRows deep;
        if (!lost.empty()) deep.push_back({tr("rec.machine.lost"), raw_text(lost)});
        deep.push_back({tr("rec.machine.backend"), raw_text(backend)});
        if (!hardware.empty()) {
            deep.push_back({tr("rec.machine.processor"), safe_text(hardware, "cpu_model")});
            std::string name = json_string_or(hardware, "gpu", "");
            if (name.empty()) name = json_string_or(in.acceleration, "device_name", "");
            if (!name.empty()) deep.push_back({tr("rec.machine.card"), raw_text(name)});
        }
        const double budget = number_at(resources, "memory_budget_mb");
        if (std::isfinite(budget)) deep.push_back({tr("rec.machine.budget"), with_unit(budget / 1024.0, 1, "unit.gib")});
        // The file counts every frame of the plan, also those left out. Only the used ones were computed.
        const double frames = number_at(end.event, "v2_frames_participating");
        const double samples = frames * number_at(work, "source_width") * number_at(work, "source_height");
        if (std::isfinite(samples) && seconds > 0.0)
            deep.push_back({tr("rec.machine.speed"), tr("rec.machine.speed_value", {tr_num(samples / seconds / 1.0e6, 2), tr_int(frames)})});
        if (number_at(end.event, "v2_bands_reused") > 0.0)
            deep.push_back({tr("rec.machine.reused"), tr("rec.of", {tr_int(number_at(end.event, "v2_bands_reused")), tr_int(number_at(end.event, "v2_band_count"))})});
        for (const auto& [key, text] : std::vector<std::pair<const char*, const char*>>{
                 {"multiband_phase_rss_within_envelope", "rec.machine.envelope"},
                 {"multiband_temp_space_ok", "rec.machine.space"},
                 {"multiband_working_set_fits_budget", "rec.machine.fits"}}) {
            if (resources.contains(key) && resources[key].is_boolean()) deep.push_back({tr(text), yes_no(resources[key].get<bool>())});
        }
        const json build = object_at(machine, "build");
        if (!build.empty()) deep.push_back({tr("rec.machine.build"), safe_text(object_at(build, "source"), "git_describe")});
        std::vector<std::string> names;
        std::vector<double> values;
        for (const auto& [key, text] : std::vector<std::pair<const char*, const char*>>{
                 {"v2_upload_seconds", "rec.step.upload"}, {"v2_kernel_seconds", "rec.step.kernel"},
                 {"v2_download_seconds", "rec.step.download"}, {"v2_cpu_scatter_seconds", "rec.step.scatter"},
                 {"v2_cpu_fold_seconds", "rec.step.fold"}, {"v2_commit_seconds", "rec.step.commit"},
                 {"v2_finalize_seconds", "rec.step.finalize"}}) {
            const double value = number_at(end.event, key);
            if (value > 0.0) { names.push_back(text); values.push_back(value); }
        }
        std::string more = note_rows(deep);
        if (!names.empty()) {
            std::vector<std::vector<std::string>> lines;
            for (size_t i = 0; i < names.size(); ++i) lines.push_back({tr(names[i]), with_unit(values[i], 1, "unit.seconds")});
            more += "<h4>" + tr("rec.step.title") + "</h4><p class=\"muted\">" + tr("rec.step.text") + "</p>" +
                    table_html({tr("rec.step.step"), tr("rec.step.seconds")}, lines);
        }
        cards += note_card("", sentence, rows, status, more);
    }
    if (cards.empty()) return std::nullopt;
    return ReportSection{tr("rec.machine.title"), cards};
}

/// The sections from SAMPLING_GEOMETRY on, in the order the run goes through them.
std::vector<ReportSection> reconstruction_sections(const ReconstructionInput& in, Findings& findings) {
    std::vector<ReportSection> out;
    for (const auto make : {rec_area, rec_weights, rec_versions, rec_sky, rec_background, rec_colours, rec_denoise, rec_result, rec_machine}) {
        if (auto section = make(in, findings); section && !section->cards_html.empty()) out.push_back(std::move(*section));
    }
    return out;
}
