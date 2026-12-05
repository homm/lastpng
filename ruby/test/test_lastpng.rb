# frozen_string_literal: true

require_relative "test_helper"

class TestLastPNG < Minitest::Test
  include PNGHelpers

  def test_encodes_rgba_round_trip
    require_vips!
    pixels = gradient_rgba(37, 23)
    png = LastPNG.encode(pixels, width: 37, height: 23, color: :rgba)

    assert_equal LastPNG::SIGNATURE, png.byteslice(0, 8)
    assert_equal Encoding::BINARY, png.encoding
    image = decode(png)
    assert_equal [37, 23, 4], [image.width, image.height, image.bands]
    assert_equal pixels, image.write_to_memory
  end

  def test_every_level_round_trips
    require_vips!
    pixels = gradient_rgba(16, 16)
    (1..6).each do |level|
      png = LastPNG.encode(pixels, width: 16, height: 16, color: :rgba, level:)
      assert_equal pixels, decode(png).write_to_memory, "level #{level}"
    end
    assert_equal LastPNG.encode(pixels, width: 16, height: 16, color: :rgba, level: 4),
                 LastPNG.encode(pixels, width: 16, height: 16, color: :rgba, level: :high)
  end

  def test_reports_chosen_representation
    pixels = ([200, 10, 10, 255] * 64).pack("C*")
    _png, info = LastPNG.encode_with_info(pixels, width: 8, height: 8, color: :rgba)
    assert_equal [8, 8], [info.width, info.height]
    refute_equal :rgba, info.color, "a single opaque color should not need RGBA"
  end

  def test_little_endian_16_bit
    require_vips!
    samples = Array.new(6 * 4 * 3) { |i| i * 1021 % 65_536 }
    big = LastPNG.encode(samples.pack("n*"), width: 6, height: 4, color: :rgb, depth: 16)
    little = LastPNG.encode(samples.pack("v*"), width: 6, height: 4, color: :rgb, depth: 16,
                                                byte_order: :little)
    assert_equal big, little

    gray = Array.new(24) { |i| i * 2741 }
    assert_equal LastPNG.encode(gray.pack("n*"), width: 6, height: 4, color: :gray, depth: 16),
                 LastPNG.encode(gray.pack("v*"), width: 6, height: 4, color: :gray, depth: 16,
                                                 byte_order: :little)
  end

  def test_indexed_input_with_palette
    require_vips!
    palette = [255, 0, 0, 0, 255, 0, 0, 0, 255].pack("C*")
    indices = [0, 1, 2, 1].pack("C*")
    png = LastPNG.encode(indices, width: 2, height: 2, color: :indexed, palette:)
    rgb = decode(png).write_to_memory.unpack("C*").each_slice(decode(png).bands).map { _1.first(3) }
    assert_equal [[255, 0, 0], [0, 255, 0], [0, 0, 255], [0, 255, 0]], rgb
  end

  def test_metadata_chunks_precede_image_data
    require_vips!
    pixels = gradient_rgba(4, 4)
    png = LastPNG.encode(pixels, width: 4, height: 4, color: :rgba, chunks: [
                           LastPNG.phys_chunk(2835), LastPNG.text_chunk("Comment", "hi"),
                         ])
    types = chunk_types(png)
    assert_equal %w[IHDR pHYs tEXt], types.first(3)
    assert_equal "IEND", types.last
    assert_includes types, "IDAT"
    image = decode(png)
    assert_equal pixels, image.write_to_memory
    assert_in_delta 2.835, image.xres, 0.001
  end

  def test_accepts_a_single_chunk
    png = LastPNG.encode("\0" * 4, width: 1, height: 1, color: :rgba, chunks: LastPNG.phys_chunk(2835))
    assert_equal %w[IHDR pHYs], chunk_types(png).first(2)
  end

  def test_rejects_invalid_chunks
    pixel = "\0" * 4
    [[["IDAT", ""]], [["tEXt"]], [["tEXt", nil]], "tEXt", [nil]].each do |chunks|
      assert_raises(ArgumentError, chunks.inspect) do
        LastPNG.encode(pixel, width: 1, height: 1, color: :rgba, chunks:)
      end
    end
  end

  def test_text_chunks
    assert_equal ["tEXt", "Comment\0caf\xE9".b], LastPNG.text_chunk("Comment", "café")
    assert_equal ["iTXt", "Title\0\0\0\0\0".b + "日本".b], LastPNG.text_chunk("Title", "日本")
    assert_raises(ArgumentError) { LastPNG.text_chunk("日本", "x") }
    assert_raises(ArgumentError) { LastPNG.text_chunk("", "x") }
  end

  def test_icc_chunk_keeps_the_input_color_family
    gray_looking_rgb = ([90, 90, 90] * 16).pack("C*")
    _png, plain = LastPNG.encode_with_info(gray_looking_rgb, width: 4, height: 4, color: :rgb)
    _png, with_icc = LastPNG.encode_with_info(gray_looking_rgb, width: 4, height: 4, color: :rgb,
                                                                chunks: LastPNG.icc_chunk("profile"))
    refute_includes %i[rgb indexed], plain.color
    assert_includes %i[rgb indexed], with_icc.color
  end

  def test_rejects_color_type_dependent_and_reserved_chunks
    %w[bKGD hIST sBIT tRNS abcd].each do |type|
      assert_raises(ArgumentError, type) do
        LastPNG.encode("\0" * 4, width: 1, height: 1, color: :rgba, chunks: [type, "\0"])
      end
    end
  end

  def test_validates_numeric_arguments
    pixel = "\0" * 4
    [{ depth: 300 }, { depth: 3 }, { width: -1 }, { width: 0 }, { width: 2**40 }, { height: 2**31 }].each do |bad|
      args = { width: 1, height: 1, color: :rgba }.merge(bad)
      assert_raises(ArgumentError, bad.inspect) { LastPNG.encode(pixel, **args) }
    end
  end

  def test_encoding_a_string_another_encode_holds_locked
    pixels = gradient_rgba(1024, 1024)
    expected = LastPNG.encode(pixels.dup.freeze, width: 1024, height: 1024, color: :rgba, level: 2)
    threads = Array.new(4) { Thread.new { LastPNG.encode(pixels, width: 1024, height: 1024, color: :rgba, level: 2) } }
    assert(threads.map(&:value).all?(expected))
    pixels << "x"
  end

  def test_a_broken_versioned_binary_reports_its_own_error
    Dir.mktmpdir do |dir|
      lib = File.expand_path("../lib", __dir__)
      FileUtils.cp_r(Dir[File.join(lib, "*")], dir)
      versioned = File.join(dir, "lastpng", RUBY_VERSION[/\A\d+\.\d+/])
      FileUtils.mkdir_p(versioned)
      File.write(File.join(versioned, "lastpng_ruby.#{RbConfig::CONFIG["DLEXT"]}"), "not a binary")
      _status, output = run_ruby(<<~RUBY)
        $LOAD_PATH.unshift(#{dir.dump})
        begin
          require "lastpng"
        rescue LoadError => e
          puts e.message
        end
      RUBY
      assert_includes output, File.join("lastpng", RUBY_VERSION[/\A\d+\.\d+/], "lastpng_ruby")
    end
  end

  def test_errors
    assert_raises(LastPNG::Error) { LastPNG.encode("short", width: 4, height: 4, color: :rgb) }
    assert_raises(ArgumentError) { LastPNG.encode("\0" * 4, width: 1, height: 1, color: :cmyk) }
    assert_raises(ArgumentError) { LastPNG.encode("\0" * 4, width: 1, height: 1, color: :rgba, level: 9) }
    assert_raises(TypeError) { LastPNG.encode(nil, width: 1, height: 1, color: :rgba) }
  end

  def test_write_to_path_and_io
    pixels = gradient_rgba(5, 5)
    expected = LastPNG.encode(pixels, width: 5, height: 5, color: :rgba)
    Dir.mktmpdir do |dir|
      path = File.join(dir, "out.png")
      LastPNG.write(path, pixels, width: 5, height: 5, color: :rgba)
      assert_equal expected, File.binread(path)
    end
    io = StringIO.new("".b)
    LastPNG.write(io, pixels, width: 5, height: 5, color: :rgba)
    assert_equal expected, io.string
  end

  def test_input_is_unlocked_after_success_and_failure
    pixels = gradient_rgba(4, 4)
    palette = "\0\0\0".b
    LastPNG.encode(pixels, width: 4, height: 4, color: :rgba)
    assert_raises(LastPNG::Error) { LastPNG.encode(pixels, width: 9, height: 9, color: :rgba, palette:) }
    pixels << "x"
    palette << "x"
    pass
  end

  def test_frozen_input_can_be_shared_between_threads
    pixels = gradient_rgba(128, 128).freeze
    expected = LastPNG.encode(pixels, width: 128, height: 128, color: :rgba)
    results = Array.new(4) { Thread.new { LastPNG.encode(pixels, width: 128, height: 128, color: :rgba) } }
    assert(results.map(&:value).all?(expected))
  end

  def test_releases_the_gvl
    pixels = gradient_rgba(1024, 1024).freeze
    ticks = 0
    started = Queue.new
    ticker = Thread.new do
      started << true
      loop { ticks += 1; Thread.pass }
    end
    started.pop
    # Only ticks counted while the encoder runs; holding the GVL would allow
    # at most a switch or two around the call.
    before = ticks
    LastPNG.encode(pixels, width: 1024, height: 1024, color: :rgba, level: 6)
    during = ticks - before
    ticker.kill.join
    assert_operator during, :>, 100
  end

  # CI sets LASTPNG_EXPECT after installing a built gem, to prove which build loaded.
  def test_loaded_the_expected_build
    expected = ENV["LASTPNG_EXPECT"] or skip "LASTPNG_EXPECT not set"
    native = $LOADED_FEATURES.grep(%r{lastpng/(?:\d+\.\d+/)?lastpng_ruby\.(?:bundle|so|dll)\z}).first
    refute_nil native, "native extension not loaded"
    spec = Gem.loaded_specs.fetch("lastpng")
    assert [spec.full_gem_path, spec.extension_dir].any? { native.start_with?(_1) },
           "#{native} is not from the installed gem"
    assert_equal expected == "precompiled", spec.platform.to_s != "ruby", "gem platform #{spec.platform}"
    assert_equal expected == "precompiled", native.match?(%r{lastpng/\d+\.\d+/lastpng_ruby}), native
  end
end
