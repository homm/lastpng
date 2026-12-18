# Apple M4 Pro

```sh
# m4pro-default.png
# m4pro-default-heavy.png
# m4pro-default-formats.png
# m4pro-qoi-benchmark.png

uv run ./plot.py m4pro-default.sqlite -o ../docs/m4pro-default.png --encoder lastpng rust-png png-ng png-zlib spng-miniz spng-ng oxipng:0,1,2,3 ect
uv run ./plot.py m4pro-default.sqlite -o ../docs/m4pro-default-heavy.png --encoder lastpng:4,5,6 oxipng:all optipng zopflipng:default oxipng-zopfli:0,4 ect:all
uv run ./plot.py m4pro-default.sqlite -o ../docs/m4pro-default-formats.png --ymax 1300 --encoder lastpng webp:all qoi jxl:1,2,3,4,5,6,7,8,9 jixel:all avif-aom:all fpng wll heic-x265
uv run ./plot.py m4pro-qoi-benchmark.sqlite -o ../docs/m4pro-qoi-benchmark.png --encoder lastpng png-zlib png-ng:2,3,4,5,6,7,8,9 rust-png oxipng:0,1,2,3 qoi
```

# AWS EC2: c8a instance

```sh
# ec2.c8a-default.png
# ec2.c8a-imazen-26.png

uv run ./plot.py ec2.c8a-default.sqlite -o ../docs/ec2.c8a-default.png --encoder lastpng rust-png png-ng png-zlib spng-miniz spng-ng oxipng:0,1,2,3 fpnge
uv run ./plot.py ec2.c8a-imazen-26.sqlite -o ../docs/ec2.c8a-imazen-26.png --encoder lastpng rust-png png-zlib png-ng oxipng
```
