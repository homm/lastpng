# frozen_string_literal: true

require "zlib"
require_relative "lastpng/version"

# Fast lossless PNG encoding of raw pixel buffers.
#
#   png = LastPNG.encode(pixels, width: 640, height: 480, color: :rgba)
#   LastPNG.write("out.png", pixels, width: 640, height: 480, color: :rgb, level: 4)
module LastPNG
  class Error < StandardError; end

  # Precompiled gems ship one extension per Ruby minor version; source builds
  # one unversioned extension. Only fall back when the versioned directory is
  # absent, so a binary that fails to load reports its own error.
  if File.directory?(File.join(__dir__, "lastpng", RUBY_VERSION[/\A\d+\.\d+/]))
    require "lastpng/#{RUBY_VERSION[/\A\d+\.\d+/]}/lastpng_ruby"
  else
    require "lastpng/lastpng_ruby"
  end

  COLORS = { gray: 0, rgb: 2, indexed: 3, gray_alpha: 4, rgba: 6 }.freeze
  LAYOUTS = { packed: 0, rgbx: 1, lxxa: 2, bilevel8: 3, gray16_le: 4 }.freeze
  LEVELS = { fastest: 1, fast: 2, balanced: 3, high: 4, higher: 5, max_effort: 6 }.freeze
  DEFAULT_LEVEL = 3
  SIGNATURE = "\x89PNG\r\n\x1a\n".b.freeze
  DEPTHS = [1, 2, 4, 8, 16].freeze
  MAX_DIMENSION = 0x7fffffff
  # Chunks that must follow PLTE or depend on the color type LastPNG chooses.
  RESERVED_CHUNKS = %w[bKGD hIST sBIT tRNS].freeze

  # Result of an encode: the PNG bytes and the representation LastPNG chose.
  Info = Struct.new(:width, :height, :color, :depth, keyword_init: true)

  class << self
    # Encode tightly packed top-to-bottom scanlines into PNG bytes.
    #
    # pixels       - binary String. Kept locked against modification while encoding.
    # color        - :gray, :rgb, :indexed, :gray_alpha or :rgba.
    # depth        - PNG bit depth (1, 2, 4, 8 or 16) of the input samples.
    # layout       - :packed (PNG sample packing), :rgbx, :lxxa, :bilevel8 or :gray16_le.
    # byte_order   - :big (PNG order) or :little for packed 16-bit samples.
    # level        - 1..6 or a name from LEVELS. Higher is smaller and slower.
    # palette      - PLTE payload (RGB triples) for :indexed input.
    # transparency - tRNS payload in PNG byte order.
    # chunks       - one [type, data] ancillary chunk or an array of them, written before PLTE
    #                and IDAT. bKGD, hIST, sBIT and tRNS are rejected: they depend on the
    #                output color type, which LastPNG chooses.
    # preserve_color_space - keep the input color family. Implied by an iCCP chunk.
    #
    # The encoder releases the GVL, so other Ruby threads run while it works. It
    # cannot be interrupted: Timeout, Thread#kill and Ctrl-C act after it returns.
    def encode(pixels, width:, height:, color:, depth: 8, layout: :packed, byte_order: :big,
               level: DEFAULT_LEVEL, palette: nil, transparency: nil, chunks: nil,
               preserve_color_space: false)
      encode_with_info(pixels, width:, height:, color:, depth:, layout:, byte_order:, level:,
                               palette:, transparency:, chunks:, preserve_color_space:).first
    end

    # Like #encode, but returns [png, Info].
    def encode_with_info(pixels, width:, height:, color:, depth: 8, layout: :packed,
                         byte_order: :big, level: DEFAULT_LEVEL, palette: nil,
                         transparency: nil, chunks: nil, preserve_color_space: false)
      raise TypeError, "pixels must be a String" unless pixels.is_a?(String)

      chunks = normalize_chunks(chunks)
      # An ICC profile only fits the color family it was made for.
      preserve_color_space ||= chunks.any? { |type, _| type == "iCCP" }
      flags = 0
      flags |= Native::PRESERVE_COLOR_SPACE if preserve_color_space
      flags |= Native::IMAGE_CHUNKS_ONLY unless chunks.empty?
      flags |= Native::LITTLE_ENDIAN_16 if byte_order(byte_order) == :little

      w, h, c, d, body = Native.encode(
        pixels, dimension(width, "width"), dimension(height, "height"), lookup(COLORS, color, "color"),
        bit_depth(depth), lookup(LAYOUTS, layout, "layout"), normalize_level(level), flags,
        palette&.b, transparency&.b
      )
      info = Info.new(width: w, height: h, color: COLORS.key(c), depth: d)
      return [body, info] if chunks.empty?

      png = String.new(SIGNATURE, capacity: body.bytesize + 1024)
      png << chunk("IHDR", [w, h, d, c, 0, 0, 0].pack("NNCCCCC"))
      chunks.each { |type, data| png << chunk(type, data) }
      png << body << chunk("IEND", "")
      [png, info]
    end

    # Encode and write to a path or an IO. Returns the number of bytes written.
    def write(destination, pixels, **options)
      png = encode(pixels, **options)
      if destination.respond_to?(:write)
        destination.write(png)
      else
        File.binwrite(destination, png)
      end
    end

    # Ancillary chunk helpers for the chunks: option.
    def icc_chunk(profile, name: "ICC Profile")
      ["iCCP", "#{name.b}\0\0".b + Zlib::Deflate.deflate(profile.b)]
    end

    def exif_chunk(exif)
      data = exif.b
      data = data.byteslice(6..) if data.start_with?("Exif\0\0".b)
      ["eXIf", data]
    end

    def xmp_chunk(xmp)
      ["iTXt", "XML:com.adobe.xmp\0\0\0\0\0".b + xmp.b]
    end

    # Resolution in pixels per metre.
    def phys_chunk(x_ppm, y_ppm = x_ppm)
      ["pHYs", [x_ppm.round, y_ppm.round, 1].pack("NNC")]
    end

    # tEXt for Latin-1 text, iTXt (UTF-8) otherwise. The keyword must be Latin-1.
    def text_chunk(keyword, text)
      keyword = latin1(keyword.to_s)
      unless keyword&.match?(/\A[^\0]{1,79}\z/n)
        raise ArgumentError, "text keyword must be 1-79 Latin-1 bytes without NUL"
      end

      if (latin1_text = latin1(text.to_s))
        ["tEXt", keyword + "\0".b + latin1_text]
      else
        ["iTXt", keyword + "\0\0\0\0\0".b + text.to_s.encode("UTF-8").b]
      end
    end

    def normalize_level(level)
      value = level.is_a?(Integer) ? level : LEVELS[level&.to_sym]
      return value if value.is_a?(Integer) && value.between?(1, 6)

      raise ArgumentError, "level must be 1..6 or one of #{LEVELS.keys.join(", ")}"
    end

    private

    def chunk(type, data)
      raise Error, "PNG chunk exceeds 2 GiB" if data.bytesize > 0x7fffffff

      payload = type.b + data
      [data.bytesize].pack("N") + payload + [Zlib.crc32(payload)].pack("N")
    end

    # Accepts nil, one [type, data] pair, or an array of pairs.
    def normalize_chunks(chunks)
      return [] if chunks.nil?
      raise ArgumentError, "chunks must be an array of [type, data] pairs" unless chunks.is_a?(Array)

      chunks = [chunks] if chunks.first.is_a?(String) || chunks.first.is_a?(Symbol)
      chunks.map do |chunk|
        unless chunk.is_a?(Array) && chunk.size == 2 && chunk[1].is_a?(String)
          raise ArgumentError, "expected a [type, data] chunk, got #{chunk.inspect[0, 60]}"
        end

        [chunk_type(chunk[0]), chunk[1].b]
      end
    end

    def chunk_type(type)
      type = type.to_s.b
      unless type.match?(/\A[a-z][A-Za-z][A-Z][A-Za-z]\z/n)
        raise ArgumentError, "#{type.inspect} is not an ancillary PNG chunk type"
      end
      if RESERVED_CHUNKS.include?(type)
        raise ArgumentError, "#{type} depends on the output color type and cannot be passed in chunks"
      end

      type
    end

    def dimension(value, name)
      value = Integer(value)
      return value if value.between?(1, MAX_DIMENSION)

      raise ArgumentError, "#{name} must be between 1 and #{MAX_DIMENSION}"
    end

    def bit_depth(value)
      value = Integer(value)
      return value if DEPTHS.include?(value)

      raise ArgumentError, "depth must be one of #{DEPTHS.join(", ")}"
    end

    def latin1(string)
      string.encode("ISO-8859-1").b
    rescue EncodingError
      nil
    end

    def lookup(table, value, name)
      table.fetch(value.to_sym) { raise ArgumentError, "unknown #{name} #{value.inspect}" }
    end

    def byte_order(value)
      value = value.to_sym
      value = little_endian? ? :little : :big if value == :native
      return value if %i[big little].include?(value)

      raise ArgumentError, "byte_order must be :big, :little or :native"
    end

    def little_endian?
      [1].pack("S") == [1].pack("S<")
    end
  end
end
