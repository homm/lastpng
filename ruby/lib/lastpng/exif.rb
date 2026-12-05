# frozen_string_literal: true

module LastPNG
  # Minimal in-place EXIF (TIFF) editing, so metadata copied from a source image
  # describes the pixels actually written.
  module Exif
    ORIENTATION = 0x0112
    EXIF_IFD_POINTER = 0x8769
    PIXEL_X_DIMENSION = 0xA002
    PIXEL_Y_DIMENSION = 0xA003
    SHORT = 3
    LONG = 4
    PREFIX = "Exif\0\0".b.freeze

    class << self
      # Returns a TIFF-structured copy of +exif+ (without the "Exif\0\0" prefix)
      # with Orientation and PixelX/YDimension rewritten, or nil if the data is
      # not valid EXIF. Tags that are absent are not added.
      def update(exif, orientation:, width:, height:)
        data = exif.b
        data = data.byteslice(PREFIX.bytesize..) if data.start_with?(PREFIX)
        data = data.dup
        short, long = { "II" => %w[v V], "MM" => %w[n N] }[data.byteslice(0, 2)]
        return unless short && data.bytesize >= 8 && data.byteslice(2, 2).unpack1(short) == 42

        exif_ifd = nil
        each_entry(data, data.byteslice(4, 4).unpack1(long), short, long) do |tag, type, offset|
          case tag
          when ORIENTATION then write(data, offset, type, orientation, short, long)
          when EXIF_IFD_POINTER then exif_ifd = data.byteslice(offset, 4).unpack1(long) if type == LONG
          end
        end
        if exif_ifd
          each_entry(data, exif_ifd, short, long) do |tag, type, offset|
            write(data, offset, type, width, short, long) if tag == PIXEL_X_DIMENSION
            write(data, offset, type, height, short, long) if tag == PIXEL_Y_DIMENSION
          end
        end
        data
      rescue RangeError
        nil
      end

      # A big-endian TIFF structure whose only entry is Orientation.
      def build(orientation:)
        "MM\0*".b + [8, 1, ORIENTATION, SHORT, 1, orientation, 0, 0].pack("NnnnNnnN")
      end

      private

      # Yields tag, type and the offset of the inline value of single-value entries.
      def each_entry(data, ifd, short, long)
        raise RangeError, "IFD out of bounds" if ifd < 8 || ifd + 2 > data.bytesize

        count = data.byteslice(ifd, 2).unpack1(short)
        raise RangeError, "IFD out of bounds" if ifd + 2 + (count * 12) > data.bytesize

        count.times do |i|
          entry = ifd + 2 + (i * 12)
          tag, type = data.byteslice(entry, 4).unpack("#{short}2")
          values = data.byteslice(entry + 4, 4).unpack1(long)
          yield tag, type, entry + 8 if values == 1
        end
      end

      def write(data, offset, type, value, short, long)
        case type
        # A SHORT cannot hold dimensions above 65535; leave such a tag unchanged.
        when SHORT then data.bytesplice(offset, 2, [value].pack(short)) if value <= 0xffff
        when LONG then data.bytesplice(offset, 4, [value].pack(long))
        end
      end
    end
  end
end
