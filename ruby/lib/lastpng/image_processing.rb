# frozen_string_literal: true

require "image_processing/vips"
require "lastpng/vips"

module LastPNG
  # Routes PNG output of ImageProcessing::Vips (and therefore Active Storage
  # variants, Shrine and CarrierWave pipelines) through LastPNG.
  #
  #   require "lastpng/image_processing"
  #   LastPNG::ImageProcessing.level = 4             # optional, default 3
  #
  #   ImageProcessing::Vips.source(file).resize_to_limit(800, 800).convert("png").call
  #   ImageProcessing::Vips.source(file).saver(lastpng: { level: 6 }).convert("png").call
  #   ImageProcessing::Vips.source(file).saver(lastpng: false).convert("png").call
  #
  # Images that need libvips' own conversion (CMYK, Lab, float, more than four
  # bands) and pngsave options LastPNG does not implement (palette, bitdepth,
  # interlace, profile, ...) fall back to libvips' pngsave.
  module ImageProcessing
    # pngsave options that LastPNG honours or that do not change the decoded image.
    HANDLED_OPTIONS = %i[compression effort filter interlace Q strip keep].freeze
    CONFIG_KEYS = %i[level metadata].freeze

    class << self
      attr_accessor :enabled, :level

      # Returns LastPNG settings for a save, or nil to use libvips.
      # Raises ArgumentError for an invalid lastpng: option.
      def settings(path, format, options)
        config = config(options.delete(:lastpng) { enabled })
        return unless config
        return unless png?(path, format, options[:saver])
        # libvips parses "out.png[compression=9]"; leave those destinations to it.
        return if path.to_s.match?(/\[[^\]]*\]\z/)
        return unless only_handled_options?(options)

        metadata = config.fetch(:metadata) do
          metadata = metadata(options)
          # Let libvips judge keep: values LastPNG does not understand.
          return unless valid_keep?(metadata)

          metadata
        end
        { level: config.fetch(:level, level), metadata: }
      end

      private

      def config(value)
        config =
          case value
          when nil, false then return
          when true then {}
          when Integer, Symbol then { level: value }
          when Hash then value
          else raise ArgumentError, "lastpng: expects true, false, a level or a Hash, got #{value.inspect}"
          end
        unknown = config.keys - CONFIG_KEYS
        raise ArgumentError, "unknown lastpng: options #{unknown.inspect}" if unknown.any?

        LastPNG.normalize_level(config.fetch(:level, level))
        LastPNG::Vips.keep_flags(config[:metadata]) if config.key?(:metadata)
        config
      end

      def png?(path, format, saver)
        return saver.to_s.casecmp?("png") if saver
        return format.to_s.casecmp?("png") if format

        File.extname(path.to_s).casecmp?(".png")
      end

      # image_processing drops options pngsave does not accept (quality:, or
      # options meant for other formats) unless saver: names the saver explicitly.
      def only_handled_options?(options)
        explicit_saver = options[:saver]
        options = options.except(:saver, :quality)
        options = options.slice(*pngsave_options) unless explicit_saver || options.empty?
        (options.keys - HANDLED_OPTIONS).empty? && !options[:interlace]
      end

      def pngsave_options
        @pngsave_options ||= ::Vips::Introspect.get("pngsave").optional_input.keys.map(&:to_sym)
      end

      # As in libvips, strip applies only when keep is not given.
      def metadata(options)
        return options[:keep] if options.key?(:keep)

        options[:strip] ? :none : :all
      end

      def valid_keep?(value)
        LastPNG::Vips.keep_flags(value)
        true
      rescue ArgumentError
        false
      end
    end

    self.enabled = true
    self.level = LastPNG::DEFAULT_LEVEL

    module SaveImage
      # image_processing 2.x passes the format positionally; 1.x does not.
      def save_image(image, path, *args, **options)
        settings = LastPNG::ImageProcessing.settings(path, args.first, options)
        return if settings && LastPNG::Vips.write(image, path, **settings)

        super(image, path, *args, **options)
      end
    end

    ::ImageProcessing::Vips::Processor.singleton_class.prepend(SaveImage)
  end
end
