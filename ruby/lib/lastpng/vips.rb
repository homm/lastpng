# frozen_string_literal: true

require "vips"
require "lastpng"
require "lastpng/exif"

module LastPNG
  # Encode Vips::Image objects. libvips decodes, resizes and converts; LastPNG
  # compresses the final pixels.
  #
  #   png = LastPNG::Vips.encode(Vips::Image.thumbnail("in.jpg", 800), level: 4)
  module Vips
    # libvips VipsForeignKeep flags.
    KEEP = { none: 0, exif: 1, xmp: 2, iptc: 4, icc: 8, other: 16, all: 31 }.freeze
    BAND_COLORS = [nil, :gray, :gray_alpha, :rgb, :rgba].freeze
    EIGHT_BIT = %i[b-w srgb rgb multiband].freeze
    SIXTEEN_BIT = %i[grey16 rgb16].freeze
    # ICC header bytes 16..19: the profile's data colour space.
    ICC_SPACES = { gray: "GRAY", rgb: "RGB " }.freeze
    TEXT_FIELD = /\Apng-comment-(\d+)-(.+)\z/m

    class << self
      # Returns PNG bytes, or nil when the image is not 8-bit sRGB/greyscale or
      # 16-bit RGB16/GREY16 with up to four bands (CMYK, Lab, float, coded, ...).
      # Callers should fall back to libvips' pngsave for those.
      #
      # metadata - true or :all keeps ICC, EXIF, XMP and PNG text; false or :none
      #            drops them. Also accepts a libvips keep flag set (Integer,
      #            Symbol, String or Array).
      def encode(image, level: LastPNG::DEFAULT_LEVEL, metadata: true)
        color, depth = pixel_format(image)
        return unless color

        keep = keep_flags(metadata)
        icc = keep.anybits?(KEEP[:icc]) && icc_for(image, color)
        exif = keep.anybits?(KEEP[:exif]) && exif_for(image)
        xmp = keep.anybits?(KEEP[:xmp]) && blob(image, "xmp-data")

        chunks = []
        chunks << LastPNG.icc_chunk(icc) if icc
        # libvips stores resolution in pixels per millimetre and always writes pHYs.
        chunks << LastPNG.phys_chunk(image.xres * 1000, image.yres * 1000) if image.xres.positive?
        chunks.concat(text_chunks(image)) if keep.anybits?(KEEP[:other])
        chunks << LastPNG.exif_chunk(exif) if exif
        chunks << LastPNG.xmp_chunk(xmp) if xmp

        LastPNG.encode(
          pixels(image),
          width: image.width, height: image.height, color:, depth:,
          byte_order: :native, level:, chunks:, preserve_color_space: !!icc
        )
      end

      # Encode and write to a path or IO. Returns false (writing nothing) when the
      # image needs libvips' own PNG conversion.
      def write(image, destination, **options)
        png = encode(image, **options) or return false
        if destination.respond_to?(:write)
          destination.write(png)
        else
          File.binwrite(destination, png)
        end
        true
      end

      def supported?(image)
        !pixel_format(image).nil?
      end

      def keep_flags(value)
        case value
        when true then KEEP[:all]
        when false, nil then KEEP[:none]
        when Integer then value
        when Symbol then KEEP.fetch(value.downcase) { raise ArgumentError, "unknown keep flag #{value.inspect}" }
        when String then keep_flags(value.split(/[\s,:|]+/).reject(&:empty?).map(&:to_sym))
        when Array then value.sum(0) { |v| keep_flags(v) }
        else raise ArgumentError, "unsupported metadata option #{value.inspect}"
        end
      end

      private

      # Evaluate the pipeline with the GVL released. ruby-vips binds
      # vips_image_write_to_memory without `blocking: true`, so its
      # Image#write_to_memory holds the GVL, and a pipeline that calls back into
      # Ruby (Vips::SourceCustom, progress signals) deadlocks. This binds the
      # same function from the library ruby-vips loaded, as a blocking call.
      def pixels(image)
        size = ::Vips::SizeStruct.new
        data = write_to_memory.call(image, size)
        raise ::Vips::Error if data.null?

        FFI::AutoPointer.new(data, ::GLib::G_FREE).get_bytes(0, size[:value])
      end

      def write_to_memory
        @write_to_memory ||= begin
          symbol = ::Vips.ffi_libraries.lazy.filter_map { |lib| lib.find_function("vips_image_write_to_memory") }.first
          raise LastPNG::Error, "libvips has no vips_image_write_to_memory" unless symbol

          FFI::Function.new(:pointer, [:pointer, ::Vips::SizeStruct.ptr], symbol, blocking: true)
        end
      end

      def pixel_format(image)
        color = BAND_COLORS[image.bands]
        return unless color && image.coding == :none

        case image.format
        when :uchar then [color, 8] if EIGHT_BIT.include?(image.interpretation)
        when :ushort then [color, 16] if SIXTEEN_BIT.include?(image.interpretation)
        end
      end

      # libvips' autorot and thumbnail rotate the pixels and drop the parsed
      # orientation, but leave the raw EXIF blob alone; pngsave re-serialises it.
      # Rewrite the same fields so consumers do not rotate the image again.
      # Invalid EXIF is dropped rather than copied unchanged.
      # Images with an orientation but no EXIF (TIFF, or set by hand) get a
      # minimal EXIF block carrying it, as pngsave does.
      def exif_for(image)
        orientation = image.get("orientation") if image.get_typeof("orientation").nonzero?
        exif = blob(image, "exif-data")
        return orientation && LastPNG::Exif.build(orientation:) unless exif

        LastPNG::Exif.update(exif, orientation: orientation || 1, width: image.width, height: image.height)
      end

      # PNG only allows a GRAY profile on greyscale images and an RGB profile on
      # RGB or indexed ones. Like pngsave, drop a profile that does not match,
      # for example an sRGB profile left on an image after colourspace(:b_w).
      def icc_for(image, color)
        icc = blob(image, "icc-profile-data") or return
        family = %i[gray gray_alpha].include?(color) ? :gray : :rgb
        icc if icc.byteslice(16, 4) == ICC_SPACES[family]
      end

      # pngsave writes png-comment-N-Key fields (keep: :other) as text chunks.
      # libvips strings are UTF-8; ruby-vips returns them as binary. Keys that
      # are not valid PNG keywords are skipped.
      def text_chunks(image)
        image.get_fields.filter_map do |name|
          match = TEXT_FIELD.match(name) or next
          [match[1].to_i, utf8(match[2]), utf8(image.get(name).to_s)]
        end.sort_by(&:first).filter_map do |_, key, text|
          LastPNG.text_chunk(key, text)
        rescue ArgumentError
          nil
        end
      end

      def utf8(string)
        string.dup.force_encoding(Encoding::UTF_8).scrub
      end

      def blob(image, name)
        return unless image.get_typeof(name).nonzero?

        data = image.get(name)
        data unless data.nil? || data.empty?
      end
    end
  end
end
