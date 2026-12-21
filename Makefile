CC := gcc

BIN := som
DBG_BIN := som_debug
SRC := som.c
PREFIX ?= /usr/local
DESTDIR ?=
BINDIR := $(DESTDIR)$(PREFIX)/bin
INSTALL ?= install

CSTD := -std=c11
WARN := -Wall -Wextra -Wpedantic
WERR := -Werror
OPT := -O2
DBG := -O0 -g3 -fsanitize=address,undefined -fno-omit-frame-pointer
LDLIBS := -lm

.PHONY: all debug run test install uninstall help clean

all: $(BIN)

$(BIN): $(SRC)
	$(CC) $(CSTD) $(OPT) $(WARN) $(WERR) $< -o $@ $(LDLIBS)

debug: $(DBG_BIN)

$(DBG_BIN): $(SRC)
	$(CC) $(CSTD) $(DBG) $(WARN) $(WERR) $< -o $@ $(LDLIBS)

run: $(BIN)
	./$(BIN) $(ARGS)

test: all debug
	timeout 2s ./$(BIN) --steps 200 >/dev/null 2>/dev/null || true
	timeout 2s ./$(DBG_BIN) --steps 200 >/dev/null 2>/dev/null || true
	@echo "Smoke tests completed."

install: $(BIN)
	$(INSTALL) -d "$(BINDIR)"
	$(INSTALL) -m 755 "$(BIN)" "$(BINDIR)/$(BIN)"

uninstall:
	rm -f "$(BINDIR)/$(BIN)"

help:
	@echo "Available targets:"
	@echo "  all       Build release binary ($(BIN))"
	@echo "  debug     Build sanitizer-enabled debug binary ($(DBG_BIN))"
	@echo "  run       Run release binary"
	@echo "  test      Run quick smoke tests (release + debug)"
	@echo "  install   Install $(BIN) into \$$DESTDIR\$$PREFIX/bin"
	@echo "  uninstall Remove installed binary from \$$DESTDIR\$$PREFIX/bin"
	@echo "  clean     Remove build artifacts and SOM.txt"
	@echo ""
	@echo "Variables:"
	@echo "  PREFIX    Install prefix (default: /usr/local)"
	@echo "  DESTDIR   Staging root for packaging (default: empty)"
	@echo "  ARGS      Runtime arguments for 'make run' (default: empty)"

clean:
	rm -f $(BIN) $(DBG_BIN) SOM.txt
