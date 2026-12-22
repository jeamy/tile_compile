#pragma once

#include <filesystem>
#include <string>

int compare_runs(const std::filesystem::path &reference,
                 const std::filesystem::path &candidate,
                 const std::string &region);
