# frozen_string_literal: true

require_relative "test_helper"

begin
  require "lastpng/image_processing"
  IMAGE_PROCESSING_AVAILABLE = true
rescue LoadError
  IMAGE_PROCESSING_AVAILABLE = false
end

# Records the options each LastPNG save receives.
module RecordLastPNGWrites
  CALLS = []

  def write(*args, **kwargs)
    CALLS << kwargs
    super
  end
end
LastPNG::Vips.singleton_class.prepend(RecordLastPNGWrites) if IMAGE_PROCESSING_AVAILABLE

class TestLastPNGImageProcessing < Minitest::Test
  include PNGHelpers

  def setup
    skip "image_processing not available" unless IMAGE_PROCESSING_AVAILABLE
    @dir = Dir.mktmpdir
    @source = File.join(@dir, "source.png")
    ::Vips::Image.new_from_memory_copy(gradient_rgba(120, 80), 120, 80, 4, :uchar).write_to_file(@source)
    @calls = RecordLastPNGWrites::CALLS.clear
  end

  def teardown
    FileUtils.remove_entry(@dir) if @dir
    LastPNG::ImageProcessing.enabled = true
    LastPNG::ImageProcessing.level = LastPNG::DEFAULT_LEVEL
  end

  def pipeline
    ImageProcessing::Vips.source(@source).resize_to_limit(60, 60)
  end

  def reference
    ImageProcessing::Vips.source(@source).resize_to_limit(60, 60)
                         .saver(lastpng: false).convert("png").call
  end

  def test_png_output_goes_through_lastpng
    result = pipeline.convert("png").call
    assert_equal 1, @calls.size
    assert_equal({ level: 3, metadata: :all }, @calls.first)
    assert_equal LastPNG::SIGNATURE, File.binread(result.path, 8)
    assert_equal ::Vips::Image.new_from_file(reference.path).write_to_memory,
                 ::Vips::Image.new_from_file(result.path).write_to_memory
  end

  def test_destination_extension_selects_lastpng
    destination = File.join(@dir, "out.png")
    pipeline.call(destination:)
    assert_equal 1, @calls.size
    assert_equal LastPNG::SIGNATURE, File.binread(destination, 8)
  end

  def test_level_and_metadata_options
    LastPNG::ImageProcessing.level = 5
    pipeline.convert("png").call
    pipeline.saver(lastpng: { level: 1 }).convert("png").call
    pipeline.saver(lastpng: 2, strip: true).convert("png").call
    assert_equal [{ level: 5, metadata: :all }, { level: 1, metadata: :all }, { level: 2, metadata: :none }],
                 @calls
  end

  def test_explicit_keep_overrides_strip_like_libvips
    icc = ::Vips::Image.new_from_file(@source).icc_transform("srgb", input_profile: "srgb").get("icc-profile-data")
    source = File.join(@dir, "icc.png")
    ::Vips::Image.new_from_file(@source).mutate { |m| m.set_type!(::Vips::BLOB_TYPE, "icc-profile-data", icc) }
                 .pngsave(source)
    pipeline = ImageProcessing::Vips.source(source).saver(strip: true, keep: :icc).convert("png")

    result = File.binread(pipeline.call.path)
    reference = File.binread(pipeline.saver(lastpng: false).call.path)
    assert_equal [{ level: 3, metadata: :icc }], @calls
    assert_includes chunk_types(reference), "iCCP"
    assert_includes chunk_types(result), "iCCP"
  end

  def test_destinations_with_vips_options_go_to_libvips
    pipeline.convert("png").call(destination: File.join(@dir, "out.png[strip]"))
    assert_empty @calls
    assert File.file?(File.join(@dir, "out.png"))
    refute File.exist?(File.join(@dir, "out.png[strip]"))
  end

  def test_options_for_other_savers_are_ignored_like_image_processing_does
    pipeline.saver(quality: 80, lossless: true, optimize_coding: true).convert("png").call
    assert_equal [{ level: 3, metadata: :all }], @calls
  end

  def test_keep_values_libvips_accepts
    pipeline.saver(keep: :ICC).convert("png").call
    assert_equal [{ level: 3, metadata: :ICC }], @calls
  end

  def test_invalid_lastpng_options_raise
    [{ lastpng: "6" }, { lastpng: { lvl: 2 } }, { lastpng: { level: 9 } }, { lastpng: { metadata: :bogus } }].each do |saver|
      assert_raises(ArgumentError, saver.inspect) { pipeline.saver(**saver).convert("png").call }
    end
  end

  def test_falls_back_to_libvips
    pipeline.saver(lastpng: false).convert("png").call
    pipeline.saver(palette: true).convert("png").call
    pipeline.saver(interlace: true).convert("png").call
    pipeline.convert("jpg").call
    LastPNG::ImageProcessing.enabled = false
    pipeline.convert("png").call
    assert_empty @calls
  end

  def test_autorotated_photos_are_not_rotated_twice
    jpeg = File.join(@dir, "photo.jpg")
    File.binwrite(jpeg, rotated_jpeg)
    pipeline = ImageProcessing::Vips.source(jpeg).resize_to_limit(20, 20)
    result = ::Vips::Image.new_from_file(pipeline.convert("png").call.path)
    reference = ::Vips::Image.new_from_file(pipeline.saver(lastpng: false).convert("png").call.path)

    assert_equal 1, @calls.size
    assert_equal [15, 20], [result.width, result.height]
    assert_equal reference.get("orientation"), result.get("orientation")
    assert_equal [15, 20], [result.autorot.width, result.autorot.height]
  end

  def test_unsupported_images_fall_back
    result = pipeline.colourspace(:lab).convert("png").call
    assert_equal 1, @calls.size
    assert_equal LastPNG::SIGNATURE, File.binread(result.path, 8)
  end
end
