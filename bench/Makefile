ARCH := $(shell uname -m)
DB := iteration-$(patsubst x86_64,amd64,$(patsubst aarch64,arm64,$(ARCH))).sqlite
export VIRTUAL_ENV :=

iteration:
	cargo build --lib --release --locked
	uv run benchmark.py $(DB) --encoder lastpng:1,2,3,4 --workers 4 --overwrite
	uv run benchmark.py $(DB) --encoder lastpng:5,6 --workers 8 --overwrite

.PHONY: docker_build docker_shell
docker_build:
	docker build --platform linux/amd64 -f build/Dockerfile -t lastpng-bench:amd64 .

docker_shell:
	docker run --rm -it --platform linux/amd64 -v "$(abspath ..):/work" \
		-v lastpng-bench-amd64-registry:/root/.cargo/registry \
		-v lastpng-bench-amd64-target:/opt/bench/target lastpng-bench:amd64 \
		bash
