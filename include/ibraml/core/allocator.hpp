
namespace ibraml {

class Allocator {
public: 
	virtual ~Allocator() = default; 
	virtual void* allocate(size_t bytes) = 0; // reservce block of memory == malloc / cudaMalloc 
	virtual void deallocate(void* ptr) = 0; // frees previously allocated block 
	virtual void copy(void* dst, const void* src, size_t bytes) = 0; // copying data 
	virtual Device device() const noexcept = 0; // deciding device type: GPU OR CPU 

	};

class CPUAllocator final : public Allocator {
public: 
	void* allocate(size_t bytes) override {
		void* ptr = std::malloc(bytes); 
		if (!ptr) throw error("CPU ALLOC FAILED") // will implement later in error.hpp 
		return ptr;
	  }
	void deallocate(void* ptr) override {
		std::free(ptr);
	}

	void copy(void* dst, const void* src, size_t bytes) override {
		std::memcpy(dst, src, bytes);
	}
	Device device() const noexcept override {
		return Device::CPU;
	}

};

std::shared_ptr<Allocator> get_allocator(Device device) {
	switch (device) {
	case Device::CPU:  return std::make_shared<CpuAllocator>();
	case Device::CUDA: throw DeviceError("CUDA not yet supported"); // keeping this here so we can add CUDA support for the library after basic implementation 
	}
}

}