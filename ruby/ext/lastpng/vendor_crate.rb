# frozen_string_literal: true

require "fileutils"

# Copies the repository's Rust crate into ext/lastpng/vendor/lastpng so the gem
# builds without the rest of the repository. Used by the Rakefile and by
# extconf.rb (git installs through Bundler run extconf.rb without rake).
module LastPNGVendor
  REPOSITORY = File.expand_path("../../..", __dir__)
  DESTINATION = File.expand_path("vendor/lastpng", __dir__)
  FILES = %w[Cargo.toml build.rs README.md LICENSE src native include vendor models].freeze

  # Returns true after copying, false outside a repository checkout
  # (for example in an unpacked source gem, which ships the copy).
  def self.copy
    manifest = File.join(REPOSITORY, "Cargo.toml")
    return false unless File.file?(manifest) && File.read(manifest).match?(/^name = "lastpng"$/)

    FileUtils.rm_rf(DESTINATION)
    FileUtils.mkdir_p(DESTINATION)
    FILES.each { |name| FileUtils.cp_r(File.join(REPOSITORY, name), DESTINATION) }
    Dir[File.join(DESTINATION, "**/.DS_Store")].each { |path| File.delete(path) }
    # Profiles only apply at the workspace root; ruby/Cargo.toml carries them.
    manifest = File.join(DESTINATION, "Cargo.toml")
    File.write(manifest, File.read(manifest).sub(/^#[^\n]*\n\[profile\.[^\[]*/m, ""))
    true
  end
end
