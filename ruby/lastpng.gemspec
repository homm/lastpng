# frozen_string_literal: true

require_relative "lib/lastpng/version"

Gem::Specification.new do |spec|
  spec.name = "lastpng"
  spec.version = LastPNG::VERSION
  spec.authors = ["Alex Gusev"]
  spec.license = "MIT"
  spec.summary = "A vibe-coded, blazingly fast PNG compressor for Ruby, ruby-vips and image_processing"
  spec.description = <<~TEXT
    Ruby bindings for LastPNG, a lossless PNG encoder written in Rust. Encodes raw
    pixel buffers and Vips::Image objects, and can transparently replace libvips'
    PNG saver in image_processing pipelines such as Active Storage variants.
  TEXT
  spec.homepage = "https://github.com/homm/lastpng"
  spec.required_ruby_version = ">= 3.2"
  spec.metadata = {
    "source_code_uri" => "https://github.com/homm/lastpng/tree/main/ruby",
    "bug_tracker_uri" => "https://github.com/homm/lastpng/issues",
    "rubygems_mfa_required" => "true",
  }

  # ext/lastpng/vendor/lastpng is a copy of the repository crate made by `rake vendor`.
  spec.files = Dir[
    "README.md", "LICENSE", "licenses/*", "lib/**/*.rb", "Cargo.toml", "Cargo.lock",
    "ext/lastpng/{Cargo.toml,extconf.rb,vendor_crate.rb}", "ext/lastpng/src/**/*.rs",
    "ext/lastpng/vendor/lastpng/**/*",
  ].reject { |path| File.directory?(path) || path.end_with?(".DS_Store") }
  spec.require_paths = ["lib"]
  spec.extensions = ["ext/lastpng/extconf.rb"]

  # Source builds need Rust 1.88+ and a C compiler; precompiled gems need neither.
  spec.add_dependency "rb_sys", "~> 0.9"
end
