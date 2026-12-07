#pragma once
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <vector>

static bool parseSizePrefix(const char* str, const char** endOut, size_t* sizeOut) {
    char* end = nullptr;
    errno = 0;
    double val = strtod(str, &end);
    if (errno != 0 || end == str || val <= 0.0) {
        return false;
    }

    if (*end == 'K' || *end == 'k') {
        val *= 1024.0;
        end++;
    } else if (*end == 'M' || *end == 'm') {
        val *= 1024.0 * 1024.0;
        end++;
    } else if (*end == 'G' || *end == 'g') {
        val *= 1024.0 * 1024.0 * 1024.0;
        end++;
    }

    if (*end == 'i' || *end == 'I') end++;
    if (*end == 'B' || *end == 'b') end++;

    if (endOut != nullptr) *endOut = end;
    if (sizeOut != nullptr) *sizeOut = (size_t)val;
    return true;
}

// Parse size strings like "16M", "256KiB", "1G", or plain numbers in bytes.
static bool parseSize(const char* str, size_t* sizeOut) {
    const char* end = nullptr;
    if (!parseSizePrefix(str, &end, sizeOut)) return false;
    return *end == '\0';
}

static size_t parseSize(const char* str) {
    size_t size = 0;
    if (!parseSize(str, &size)) {
        fprintf(stderr, "Invalid size suffix: %s\n", str);
        exit(EXIT_FAILURE);
    }
    return size;
}

static void formatSizeLabel(size_t bytes, char* label, size_t label_size) {
    if (bytes >= 1024UL * 1024 * 1024 && bytes % (1024UL * 1024 * 1024) == 0) {
        snprintf(label, label_size, "%zuGiB", bytes / (1024UL * 1024 * 1024));
    } else if (bytes >= 1024UL * 1024 && bytes % (1024UL * 1024) == 0) {
        snprintf(label, label_size, "%zuMiB", bytes / (1024UL * 1024));
    } else if (bytes >= 1024UL && bytes % 1024UL == 0) {
        snprintf(label, label_size, "%zuKiB", bytes / 1024UL);
    } else {
        snprintf(label, label_size, "%zuB", bytes);
    }
}

struct BenchResult {
    double min_us;
    double avg_us;
    double median_us;
};

static BenchResult computeStats(const std::vector<float>& times_ms) {
    std::vector<float> sorted = times_ms;
    std::sort(sorted.begin(), sorted.end());

    double sum = 0;
    for (float t : sorted) sum += t;

    BenchResult r;
    r.min_us = sorted.front() * 1000.0;
    r.avg_us = (sum / sorted.size()) * 1000.0;
    r.median_us = sorted[sorted.size() / 2] * 1000.0;
    return r;
}
