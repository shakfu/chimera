/*
 * stb_impl.cpp - Implementation file for stb_image and stb_image_write.
 *
 * stb_image.h is vendored in internal/ (v2.34, from llama.cpp b12977, the last
 * pin that shipped it). sd.cpp's copy is v2.28 and lacks later decoder fixes;
 * `serve` decodes uploaded images with it.
 */

#include <algorithm>  // stb_image_write uses std::min in C++ mode

#define STB_IMAGE_IMPLEMENTATION
#include "internal/stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"
