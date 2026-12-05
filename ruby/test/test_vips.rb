# frozen_string_literal: true

require_relative "test_helper"
require "lastpng/vips" if VIPS_AVAILABLE

class TestLastPNGVips < Minitest::Test
  include PNGHelpers

  def setup
    require_vips!
  end

  def image(bands, format: :uchar, interpretation: nil)
    base = ::Vips::Image.new_from_memory_copy(gradient_rgba(40, 30), 40, 30, 4, :uchar)
    base = base.extract_band(0, n: bands) if bands < 4
    base = base.cast(format, shift: true) if format != :uchar
    interpretation ||= {
      uchar: bands < 3 ? :"b-w" : :srgb,
      ushort: bands < 3 ? :grey16 : :rgb16,
    }.fetch(format)
    base.copy(interpretation:)
  end

  def test_round_trips_8_bit_band_counts
    (1..4).each do |bands|
      source = image(bands)
      png = LastPNG::Vips.encode(source)
      decoded = decode(png)
      assert_equal source.bands, decoded.bands, "bands #{bands}"
      assert_equal source.write_to_memory, decoded.write_to_memory, "bands #{bands}"
    end
  end

  def test_round_trips_16_bit
    [1, 3, 4].each do |bands|
      source = image(bands, format: :ushort)
      decoded = decode(LastPNG::Vips.encode(source))
      assert_equal :ushort, decoded.format
      assert_equal source.write_to_memory, decoded.write_to_memory, "bands #{bands}"
    end
  end

  def test_unsupported_images_return_nil
    assert_nil LastPNG::Vips.encode(image(4).copy(interpretation: :cmyk))
    assert_nil LastPNG::Vips.encode(image(3).cast(:float))
    refute LastPNG::Vips.supported?(image(3).cast(:float))
  end

  def test_keeps_icc_exif_and_xmp
    icc = image(3).icc_transform("srgb", input_profile: "srgb").get("icc-profile-data")
    xmp = "<x:xmpmeta xmlns:x='adobe:ns:meta/'/>".b
    source = image(3).mutate do |m|
      m.set_type!(::Vips::BLOB_TYPE, "icc-profile-data", icc)
      m.set_type!(::Vips::BLOB_TYPE, "xmp-data", xmp)
    end

    png = LastPNG::Vips.encode(source)
    assert_equal %w[IHDR iCCP pHYs iTXt], chunk_types(png).first(4)
    decoded = decode(png)
    assert_equal icc, decoded.get("icc-profile-data")
    assert_equal xmp, decoded.get("xmp-data").b
    assert_equal source.write_to_memory, decoded.write_to_memory

    stripped = LastPNG::Vips.encode(source, metadata: false)
    refute_includes chunk_types(stripped), "iCCP"
    refute_includes chunk_types(stripped), "iTXt"
    assert_includes chunk_types(LastPNG::Vips.encode(source, metadata: :icc)), "iCCP"
  end

  def test_exif_describes_the_written_pixels
    source = ::Vips::Image.new_from_buffer(rotated_jpeg, "")
    assert_equal 6, source.get("orientation")

    rotated = decode(LastPNG::Vips.encode(source.autorot))
    assert_equal [30, 40], [rotated.width, rotated.height]
    assert_equal 1, rotated.get("orientation")
    assert_equal [30, 40], [rotated.autorot.width, rotated.autorot.height], "must not rotate twice"
    assert_match(/\A30\b/, rotated.get("exif-ifd2-PixelXDimension"))
    assert_match(/\A40\b/, rotated.get("exif-ifd2-PixelYDimension"))

    unrotated = decode(LastPNG::Vips.encode(source))
    assert_equal 6, unrotated.get("orientation")
    assert_includes chunk_types(LastPNG::Vips.encode(source)), "eXIf"
    refute_includes chunk_types(LastPNG::Vips.encode(source, metadata: %i[icc xmp])), "eXIf"
  end

  def test_orientation_without_exif_is_kept
    source = image(3).mutate { |m| m.set_type!(GObject::GINT_TYPE, "orientation", 6) }
    assert_equal 0, source.get_typeof("exif-data")

    decoded = decode(LastPNG::Vips.encode(source))
    assert_equal decode(source.pngsave_buffer).get("orientation"), decoded.get("orientation")
    assert_equal 6, decoded.get("orientation")
    refute_includes chunk_types(LastPNG::Vips.encode(source, metadata: :icc)), "eXIf"
    refute_includes chunk_types(LastPNG::Vips.encode(image(3))), "eXIf"
  end

  def test_invalid_exif_is_dropped
    source = image(3).mutate { |m| m.set_type!(::Vips::BLOB_TYPE, "exif-data", "Exif\0\0garbage".b) }
    refute_includes chunk_types(LastPNG::Vips.encode(source)), "eXIf"
  end

  def test_pipelines_that_call_back_into_ruby_do_not_deadlock
    status, output = run_ruby(<<~RUBY)
      require "lastpng/vips"
      require "stringio"
      jpeg = Vips::Image.black(2400, 1600, bands: 3).add([30, 90, 160]).cast(:uchar).jpegsave_buffer
      io = StringIO.new(jpeg)
      source = Vips::SourceCustom.new
      source.on_read { |length| io.read(length) }
      source.on_seek { |offset, whence| io.seek(offset, whence) }
      image = Vips::Image.new_from_source(source, "", access: :sequential).resize(0.25)
      png = LastPNG::Vips.encode(image)
      puts png ? "encoded \#{Vips::Image.new_from_buffer(png, "").size.inspect}" : "fallback"
    RUBY
    assert status.success?, output
    assert_includes output, "encoded [600, 400]"
  end

  def test_pipeline_evaluation_releases_the_gvl
    jpeg = ::Vips::Image.gaussnoise(3000, 2000).cast(:uchar).bandjoin([128, 64]).jpegsave_buffer
    pipeline = -> { ::Vips::Image.new_from_buffer(jpeg, "").resize(0.6) }
    ticks = 0
    started = Queue.new
    ticker = Thread.new do
      started << true
      loop { ticks += 1; Thread.pass }
    end
    started.pop
    rate = lambda do |&work|
      before = ticks
      start = Process.clock_gettime(Process::CLOCK_MONOTONIC)
      work.call
      (ticks - before) / (Process.clock_gettime(Process::CLOCK_MONOTONIC) - start)
    end
    reference = rate.call { pipeline.call.pngsave_buffer(compression: 1) }
    lastpng = rate.call { LastPNG::Vips.encode(pipeline.call, level: 1) }
    ticker.kill.join
    # Holding the GVL for decode and resize let the other thread run about 15%
    # as often as under pngsave; releasing it brings this to about 85%.
    assert_operator lastpng, :>, reference * 0.4
  end

  def test_drops_an_icc_profile_of_the_wrong_color_family
    icc = image(3).icc_transform("srgb", input_profile: "srgb").get("icc-profile-data")
    rgb = image(3).mutate { |m| m.set_type!(::Vips::BLOB_TYPE, "icc-profile-data", icc) }
    gray = rgb.colourspace(:"b-w")
    assert_equal 1, gray.bands

    refute_includes chunk_types(gray.pngsave_buffer), "iCCP"
    refute_includes chunk_types(LastPNG::Vips.encode(gray)), "iCCP"
    assert_includes chunk_types(LastPNG::Vips.encode(rgb)), "iCCP"
  end

  def test_keeps_png_text_like_pngsave
    source = image(3).mutate do |m|
      m.set_type!(GObject::GSTR_TYPE, "png-comment-0-Comment", "made by a test")
      m.set_type!(GObject::GSTR_TYPE, "png-comment-1-Title", "日本")
    end
    # pngsave writes tEXt, zTXt or iTXt depending on the libvips build, and the
    # loader may renumber fields; compare the decoded text by keyword.
    [LastPNG::Vips.encode(source), source.pngsave_buffer].each do |png|
      decoded = decode(png)
      text = decoded.get_fields.grep(/\Apng-comment-/).to_h do |name|
        [name.sub(/\Apng-comment-\d+-/, ""), decoded.get(name).dup.force_encoding("UTF-8")]
      end
      assert_equal({ "Comment" => "made by a test", "Title" => "日本" }, text)
    end
    assert_includes chunk_types(LastPNG::Vips.encode(source)), "tEXt"
    assert_empty chunk_types(LastPNG::Vips.encode(source, metadata: %i[icc exif xmp])) & %w[tEXt zTXt iTXt]
  end

  def test_coded_images_are_not_supported
    labq = ::Vips::Image.black(4, 4, bands: 3).copy(interpretation: :lab).Lab2LabQ
    assert_equal :labq, labq.coding
    refute LastPNG::Vips.supported?(labq)
    assert_nil LastPNG::Vips.encode(labq)
    # Older libvips lets a coded image be retagged as sRGB; newer releases
    # refuse, so check the coding guard with a stand-in.
    header = Struct.new(:bands, :coding, :format, :interpretation)
    assert LastPNG::Vips.supported?(header.new(4, :none, :uchar, :srgb))
    refute LastPNG::Vips.supported?(header.new(4, :rad, :uchar, :srgb))
  end

  def test_exif_short_dimensions_that_do_not_fit_are_left_alone
    tiff = "MM\0*".b + [8].pack("N") +
           [1, 0x8769, 4, 1, 26, 0].pack("nnnNNN") +
           [2, 0xA002, 3, 1, 100, 0, 0xA003, 3, 1, 50, 0, 0].pack("nnnNnnnnNnnN")
    updated = LastPNG::Exif.update(tiff, orientation: 1, width: 70_000, height: 300)
    assert_equal [100, 300], [updated.byteslice(36, 2).unpack1("n"), updated.byteslice(48, 2).unpack1("n")]
  end

  def test_keep_flags
    assert_equal 31, LastPNG::Vips.keep_flags(true)
    assert_equal 0, LastPNG::Vips.keep_flags(:none)
    assert_equal 9, LastPNG::Vips.keep_flags(%i[icc exif])
    assert_equal 9, LastPNG::Vips.keep_flags("icc:exif")
    assert_equal 8, LastPNG::Vips.keep_flags(:ICC)
    assert_raises(ArgumentError) { LastPNG::Vips.keep_flags(:bogus) }
  end
end
