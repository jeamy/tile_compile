// Whether the camera profile of the stretch fits the frames. Said only where it is plain that it doesn't: the headers
// name another camera, or the frames are larger than the profile's sensor. The web interface holds the same rule before
// a start (pi-roam-tile-compile, `config/camera.ts`): a change here belongs there too. Included by report_generator.cpp
// inside its unnamed namespace.

struct KnownCamera {
    const char* profile;
    const char* name;  // regex on the name in lower case, letters and digits alone
    double width, height;  // the sensor; 0: not one size
};

const std::vector<KnownCamera>& known_cameras() {
    static const std::vector<KnownCamera> known = {
        {"Sony IMX571 (ASI2600/QHY268)", "imx571|asi2600|qhy268", 6280, 4210},
        {"Sony IMX455 (ASI6200/QHY600)", "imx455|asi6200|qhy600", 9600, 6422},
        {"Sony IMX410 (ASI2400)", "imx410|asi2400", 6072, 4042},
        {"Sony IMX294 (ASI294)", "imx294|asi294", 8288, 5644},
        {"Sony IMX533 (ASI533)", "imx533|asi533", 3008, 3008},
        {"Sony IMX676 (ASI676)", "imx676|asi676", 3552, 3552},
        {"Sony IMX585 (ASI585) - STARVIS 2", "imx585|asi585", 3856, 2180},
        {"Sony IMX662 (ASI662) - STARVIS 2", "imx662|asi662", 1936, 1100},
        {"Sony IMX678 (ASI678) - STARVIS 2", "imx678|asi678", 3856, 2180},
        {"Sony IMX415 (DWARF II)", "imx415|dwarf(ii|2)(?!i)", 3864, 2192},
        {"Sony IMX462 (ASI462)", "imx462|asi462", 1944, 1096},
        {"Sony IMX715 (ASI715)", "imx715|asi715", 3864, 2192},
        {"Sony IMX482 (ASI482)", "imx482|asi482", 1936, 1096},
        {"Sony IMX183 (ASI183)", "imx183|asi183", 5544, 3694},
        {"Sony IMX178 (ASI178)", "imx178|asi178", 3096, 2080},
        {"Sony IMX224 (ASI224)", "imx224|asi224", 1304, 976},
        {"Panasonic MN34230 (ASI1600)", "mn34230|asi1600", 4656, 3520},
        {"ZWO Seestar S50", "seestars50", 1944, 1096},
        {"ZWO Seestar S30", "seestars30(?!p)", 1936, 1100},
        {"Canon EOS (Legacy - 300D/40D/20D)", "canoneos(300d|20d|40d)(?!\\d)", 0, 0},
        {"Canon EOS (Modern - 60D/600D/500D)", "canon", 0, 0},
        {"Nikon DSLR (Legacy - D3/D300/D90)", "nikond(3|300|90)(?!\\d)", 0, 0},
        {"Nikon DSLR (Modern - D5100/D7200)", "nikon", 0, 0},
    };
    return known;
}

std::string plain_name(const std::string& text) {
    std::string out;
    for (const unsigned char c : text)
        if (c < 128 && std::isalnum(c)) out.push_back(static_cast<char>(std::tolower(c)));
    return out;
}

/// The maker's two profiles hardly differ, and which of them a model belongs to isn't always plain.
std::string camera_family(const std::string& profile) {
    const std::string name = plain_name(profile);
    for (const char* maker : {"canon", "nikon"})
        if (name.rfind(maker, 0) == 0) return maker;
    return name;
}

struct CameraMisfit {
    std::string better;    // the profile to take
    bool by_size = false;  // the frames are larger than the sensor, no other camera is named
};

/// `profile`: the one the stretch used. Nothing where it fits, belongs to no camera, or nothing plain can be said.
std::optional<CameraMisfit> camera_misfit(const std::string& profile, const std::string& camera, double width, double height) {
    const KnownCamera* own = nullptr;
    const KnownCamera* taken = nullptr;
    const std::string name = plain_name(camera);
    for (const auto& one : known_cameras()) {
        if (own == nullptr && plain_name(one.profile) == plain_name(profile)) own = &one;
        if (taken == nullptr && std::regex_search(name, std::regex(one.name))) taken = &one;
    }
    if (own == nullptr) return std::nullopt;
    if (taken != nullptr) {
        if (camera_family(taken->profile) == camera_family(own->profile)) return std::nullopt;
        return CameraMisfit{taken->profile, false};
    }
    if (own->width <= 0.0 || !(width > 0.0) || !(height > 0.0)) return std::nullopt;
    if (std::max(width, height) > own->width || std::min(width, height) > own->height) return CameraMisfit{"rec709", true};
    return std::nullopt;
}
