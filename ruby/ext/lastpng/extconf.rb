# frozen_string_literal: true

require "mkmf"
require "rb_sys/mkmf"

require_relative "vendor_crate"

# Source gems ship the copied crate. Git checkouts (Bundler `git:`/`github:`
# sources) run this file without rake, so copy it from the repository here.
unless File.file?(File.join(LastPNGVendor::DESTINATION, "Cargo.toml")) || LastPNGVendor.copy
  abort "The LastPNG crate is missing from ext/lastpng/vendor and no repository checkout was found."
end

# Cargo.lock pins the dependencies, but cargo runs without --locked: the vendored
# crate follows the repository, and a version bump there must only refresh its
# own lock entry instead of failing the build. CI checks the lock is current.
create_rust_makefile("lastpng/lastpng_ruby") do |r|
  r.profile = ENV.fetch("RB_SYS_CARGO_PROFILE", :release).to_sym
end
