# NVIDIA-targeted build, as the fixture ships. Porting this is part of the task:
# nvcc -> hipcc, -arch=sm_XX -> --offload-arch=gfx..., .cu -> .hip.

NVCC    ?= nvcc
ARCH    ?= the NVIDIA baseline
TARGET  := vectorAdd
SRC     := vectorAdd.cu

$(TARGET): $(SRC)
	$(NVCC) -arch=$(ARCH) -o $@ $<

.PHONY: run clean
run: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET)
