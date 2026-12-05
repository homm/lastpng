# frozen_string_literal: true

require "minitest/autorun"
require "tmpdir"
require "fileutils"
require "rbconfig"
require "lastpng"

begin
  require "vips"
  VIPS_AVAILABLE = true
rescue LoadError
  VIPS_AVAILABLE = false
end

module PNGHelpers
  def gradient_rgba(width, height)
    Array.new(width * height) { |i| [i % 256, (i * 3) % 256, (i / width) % 256, 255 - (i % 7)] }
      .flatten.pack("C*")
  end

  def decode(png)
    ::Vips::Image.new_from_buffer(png, "")
  end

  def chunk_types(png)
    types = []
    offset = 8
    while offset < png.bytesize
      length, type = png.byteslice(offset, 8).unpack("Na4")
      types << type
      offset += length + 12
    end
    types
  end

  # A 40x30 JPEG whose EXIF says to rotate it 90 degrees clockwise (orientation 6).
  def rotated_jpeg
    image = ::Vips::Image.new_from_memory_copy(gradient_rgba(40, 30), 40, 30, 4, :uchar).extract_band(0, n: 3)
    image = image.mutate { |m| m.set_type!(GObject::GINT_TYPE, "orientation", 6) }
    image.jpegsave_buffer
  end

  # Runs Ruby code in a child process with this process's load path. Returns
  # [status, output], or flunks if it does not finish (a deadlocked child ignores
  # SIGTERM because it holds the GVL, so it is killed with SIGKILL).
  def run_ruby(code, timeout: 30)
    reader, writer = IO.pipe
    args = $LOAD_PATH.flat_map { |dir| ["-I", dir] }
    pid = Process.spawn(RbConfig.ruby, *args, "-e", code, out: writer, err: writer)
    writer.close
    deadline = Process.clock_gettime(Process::CLOCK_MONOTONIC) + timeout
    until (status = Process.wait2(pid, Process::WNOHANG)&.last)
      if Process.clock_gettime(Process::CLOCK_MONOTONIC) > deadline
        Process.kill(:KILL, pid)
        Process.wait(pid)
        flunk "child process did not finish in #{timeout}s:\n#{reader.read}"
      end
      sleep 0.05
    end
    [status, reader.read]
  ensure
    reader&.close
  end

  def require_vips!
    skip "ruby-vips/libvips not available" unless VIPS_AVAILABLE
  end
end
