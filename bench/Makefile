export VIRTUAL_ENV :=

.PHONY: iteration
iteration: build
	uv run benchmark.py $(DB) --encoder lastpng:1,2,3,4 --workers 4 --overwrite
	uv run benchmark.py $(DB) --encoder lastpng:5,6 --workers 8 --overwrite

.PHONY: build
build: prepare-worktree
	cargo build --lib --release --locked

.PHONY: prepare-worktree
prepare-worktree:
	@set -e; cd ..; \
	[ -f .git ] || exit 0; \
	main=$$(git worktree list --porcelain | sed -n '1s/^worktree //p'); \
	[ -n "$$main" ] && [ "$$main" != "$$(pwd -P)" ] || exit 0; \
	for path in bench/.build bench/target bench/.venv; do \
		if [ -d "$$main/$$path" ] && [ ! -e "$$path" ] && [ ! -L "$$path" ]; then \
			ln -s "$$main/$$path" "$$path"; \
		fi; \
	done

.PHONY: docker_build
docker_build:
	docker build --platform linux/amd64 -f build/Dockerfile -t lastpng-bench:amd64 .

.PHONY: docker_shell
docker_shell:
	docker run --rm -it --platform linux/amd64 -v "$(abspath ..):/work" \
		-v lastpng-bench-amd64-registry:/root/.cargo/registry \
		-v lastpng-bench-amd64-target:/opt/bench/target lastpng-bench:amd64 \
		bash
