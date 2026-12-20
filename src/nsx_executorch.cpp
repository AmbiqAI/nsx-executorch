#include "nsx_executorch.h"

#include <cstring>

#include "am_mcu_apollo.h"
#include "nsx_core.h"
#if defined(NSX_EXECUTORCH_ENABLE_HELIA_AOT)
#include "nsx_helia_aot.h"
#endif
#include <executorch/extension/data_loader/buffer_data_loader.h>
#include <executorch/runtime/core/evalue.h>
#include <executorch/runtime/core/event_tracer.h>
#include <executorch/runtime/core/hierarchical_allocator.h>
#include <executorch/runtime/core/memory_allocator.h>
#include <executorch/runtime/executor/memory_manager.h>
#include <executorch/runtime/executor/method.h>
#include <executorch/runtime/executor/program.h>
#include <executorch/runtime/platform/platform.h>
#include <executorch/runtime/platform/runtime.h>
#include <executorch/schema/program_generated.h>

namespace {

using executorch::runtime::Error;

std::uint32_t error_code(Error error) {
  return static_cast<std::uint32_t>(error);
}

nsx::executorch::RunResult fail(
    nsx::executorch::Stage stage,
    Error error = Error::Ok,
    std::size_t input_count = 0,
    std::size_t output_count = 0,
    std::size_t planned_bytes_required = 0,
    std::uint32_t execution_cycles = 0) {
  return {stage, error_code(error), input_count, output_count,
          planned_bytes_required, execution_cycles};
}

class OperatorEventTracer final : public executorch::runtime::EventTracer {
 public:
  // `plan` is the execution plan of the method being run, or nullptr; it is
  // only used to name operators and delegates in the events handed to the
  // callbacks.
  OperatorEventTracer(
      const nsx::executorch::ProfilingCallbacks* callbacks,
      const executorch_flatbuffer::ExecutionPlan* plan)
      : callbacks_(callbacks), plan_(plan) {}

  void create_event_block(const char*) override {}

  executorch::runtime::EventTracerEntry start_profiling(
      const char* name,
      executorch::runtime::ChainID chain_id =
          executorch::runtime::kUnsetChainId,
      executorch::runtime::DebugHandle debug_handle =
          executorch::runtime::kUnsetDebugHandle) override {
    executorch::runtime::EventTracerEntry entry{};
    entry.event_id = -1;
    if (callbacks_ == nullptr || callbacks_->begin_operator == nullptr ||
        callbacks_->end_operator == nullptr) {
      return entry;
    }

    nsx::executorch::OperatorKind kind;
    if (std::strcmp(name, "OPERATOR_CALL") == 0) {
      kind = nsx::executorch::OperatorKind::kKernel;
    } else if (std::strcmp(name, "DELEGATE_CALL") == 0) {
      kind = nsx::executorch::OperatorKind::kDelegate;
    } else {
      return entry;
    }

    if (chain_id == executorch::runtime::kUnsetChainId) {
      chain_id = current_chain_id();
    }
    if (debug_handle == executorch::runtime::kUnsetDebugHandle) {
      debug_handle = current_debug_handle();
    }
    nsx::executorch::OperatorEvent event = {
        kind, static_cast<std::int32_t>(chain_id),
        static_cast<std::uint32_t>(debug_handle), nullptr, nullptr};
    resolve_identity(event);
    entry.event_id = callbacks_->begin_operator(callbacks_->user_data, event);
    entry.chain_id = chain_id;
    entry.debug_handle = debug_handle;
    return entry;
  }

  void end_profiling(executorch::runtime::EventTracerEntry entry) override {
    if (callbacks_ != nullptr && callbacks_->end_operator != nullptr &&
        entry.event_id >= 0) {
      callbacks_->end_operator(
          callbacks_->user_data, static_cast<std::uint32_t>(entry.event_id));
    }
  }

  void track_allocation(executorch::runtime::AllocatorID, std::size_t) override {}
  executorch::runtime::AllocatorID track_allocator(const char*) override {
    return 0;
  }
  executorch::runtime::EventTracerEntry start_profiling_delegate(
      const char*, executorch::runtime::DelegateDebugIntId) override {
    return {};
  }
  void end_profiling_delegate(
      executorch::runtime::EventTracerEntry, const void*, std::size_t) override {}
  void log_profiling_delegate(
      const char*,
      executorch::runtime::DelegateDebugIntId,
      et_timestamp_t,
      et_timestamp_t,
      const void*,
      std::size_t) override {}
  executorch::runtime::Result<bool> log_evalue(
      const executorch::runtime::EValue&,
      executorch::runtime::LoggedEValueType) override {
    return true;
  }
  executorch::runtime::Result<bool> log_intermediate_output_delegate(
      const char*,
      executorch::runtime::DelegateDebugIntId,
      const executorch::aten::Tensor&) override {
    return true;
  }
  executorch::runtime::Result<bool> log_intermediate_output_delegate(
      const char*,
      executorch::runtime::DelegateDebugIntId,
      executorch::aten::ArrayRef<executorch::aten::Tensor>) override {
    return true;
  }
  executorch::runtime::Result<bool> log_intermediate_output_delegate(
      const char*, executorch::runtime::DelegateDebugIntId, const int&) override {
    return true;
  }
  executorch::runtime::Result<bool> log_intermediate_output_delegate(
      const char*, executorch::runtime::DelegateDebugIntId, const bool&) override {
    return true;
  }
  executorch::runtime::Result<bool> log_intermediate_output_delegate(
      const char*, executorch::runtime::DelegateDebugIntId, const double&) override {
    return true;
  }
  void set_delegation_intermediate_output_filter(
      executorch::runtime::EventTracerFilterBase*) override {}

 private:
  // Method::execute() traces OPERATOR_CALL/DELEGATE_CALL with the chain index
  // and the instruction index within that chain as the debug handle, so the
  // pair addresses one Instruction in the plan. Method::init() already
  // resolved every KernelCall/DelegateCall through these same tables; the
  // bounds checks here only keep an out-of-plan event from being named.
  void resolve_identity(nsx::executorch::OperatorEvent& event) const {
    if (plan_ == nullptr || plan_->chains() == nullptr || event.chain_index < 0 ||
        static_cast<std::uint32_t>(event.chain_index) >= plan_->chains()->size()) {
      return;
    }
    const auto* chain = plan_->chains()->Get(event.chain_index);
    if (chain == nullptr || chain->instructions() == nullptr ||
        event.instruction_index >= chain->instructions()->size()) {
      return;
    }
    const auto* instruction = chain->instructions()->Get(event.instruction_index);
    if (instruction == nullptr) {
      return;
    }
    switch (event.kind) {
      case nsx::executorch::OperatorKind::kKernel: {
        const auto* call = instruction->instr_args_as_KernelCall();
        if (call == nullptr || plan_->operators() == nullptr || call->op_index() < 0 ||
            static_cast<std::uint32_t>(call->op_index()) >= plan_->operators()->size()) {
          return;
        }
        const auto* op = plan_->operators()->Get(call->op_index());
        if (op == nullptr || op->name() == nullptr) {
          return;
        }
        event.name = op->name()->c_str();
        event.overload = op->overload() != nullptr ? op->overload()->c_str() : nullptr;
        return;
      }
      case nsx::executorch::OperatorKind::kDelegate: {
        const auto* call = instruction->instr_args_as_DelegateCall();
        if (call == nullptr || plan_->delegates() == nullptr || call->delegate_index() < 0 ||
            static_cast<std::uint32_t>(call->delegate_index()) >= plan_->delegates()->size()) {
          return;
        }
        const auto* delegate = plan_->delegates()->Get(call->delegate_index());
        if (delegate == nullptr || delegate->id() == nullptr) {
          return;
        }
        event.name = delegate->id()->c_str();
        return;
      }
    }
  }

  const nsx::executorch::ProfilingCallbacks* callbacks_;
  const executorch_flatbuffer::ExecutionPlan* plan_;
};

// The execution plan behind a method name. Program keeps its flatbuffer root
// private, so re-read it from the same bytes Program::load() just accepted
// (the root table sits at offset 0 of a .pte; segments follow it).
const executorch_flatbuffer::ExecutionPlan* find_execution_plan(
    const void* program_data, const char* method_name) {
  const auto* program = executorch_flatbuffer::GetProgram(program_data);
  if (program == nullptr || program->execution_plan() == nullptr ||
      method_name == nullptr) {
    return nullptr;
  }
  for (const auto* plan : *program->execution_plan()) {
    if (plan != nullptr && plan->name() != nullptr &&
        std::strcmp(plan->name()->c_str(), method_name) == 0) {
      return plan;
    }
  }
  return nullptr;
}

}  // namespace

extern "C" void et_pal_init(void) {
  // Cortex-M55 implements DWT CYCCNT as an alias of the PMU cycle counter.
  // Enable the SoC debug clock and the architectural PMU explicitly so cycle
  // measurement never depends on a debugger having configured them first.
  (void)am_hal_debug_enable();
  CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
  ARM_PMU_Enable();
  ARM_PMU_CYCCNT_Reset();
  ARM_PMU_CNTR_Enable(PMU_CNTENSET_CCNTR_ENABLE_Msk);
  DWT->CYCCNT = 0;
  DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
  __DSB();
  __ISB();
}

extern "C" void et_pal_abort(void) {
  __disable_irq();
  while (true) {
    __BKPT(0);
  }
}

extern "C" et_timestamp_t et_pal_current_ticks(void) {
  return DWT->CYCCNT;
}

extern "C" et_tick_ratio_t et_pal_ticks_to_ns_multiplier(void) {
  extern std::uint32_t SystemCoreClock;
  return {1000000000ULL, SystemCoreClock == 0 ? 1ULL : SystemCoreClock};
}

extern "C" void et_pal_emit_log_message(
    et_timestamp_t,
    et_pal_log_level_t,
    const char*,
    const char*,
    std::size_t,
    const char*,
    std::size_t) {}

extern "C" void* et_pal_allocate(std::size_t) { return nullptr; }
extern "C" void et_pal_free(void*) {}

#if defined(NSX_EXECUTORCH_ENABLE_HELIA_AOT)
namespace nsx::executorch::detail {
void register_helia_aot_backend();  // src/helia_aot_backend.cpp
}  // namespace nsx::executorch::detail
#endif

namespace nsx::executorch {

RunResult run_once_profiled(
    const void* program_data,
    std::size_t program_size,
    Buffer method_arena,
    Buffer planned_arena,
    Buffer temporary_arena,
    const Buffer* inputs,
    std::size_t input_count,
    Buffer* outputs,
    std::size_t output_count,
    const ProfilingCallbacks* profiling) {
  using ::executorch::extension::BufferDataLoader;
  using ::executorch::runtime::HierarchicalAllocator;
  using ::executorch::runtime::MemoryAllocator;
  using ::executorch::runtime::MemoryManager;
  using ::executorch::runtime::Method;
  using ::executorch::runtime::Program;
  using ::executorch::runtime::Span;

  if (program_data == nullptr || program_size == 0 || method_arena.data == nullptr ||
      method_arena.size == 0 || planned_arena.data == nullptr ||
      temporary_arena.data == nullptr || (input_count != 0 && inputs == nullptr) ||
      (output_count != 0 && outputs == nullptr)) {
    return fail(Stage::kInvalidArgument);
  }
  if (profiling != nullptr &&
      ((profiling->begin_operator == nullptr) !=
       (profiling->end_operator == nullptr))) {
    return fail(Stage::kInvalidArgument);
  }
#if !defined(ET_EVENT_TRACER_ENABLED)
  if (profiling != nullptr && profiling->begin_operator != nullptr) {
    return fail(Stage::kProfilingUnavailable, Error::NotSupported);
  }
#endif

  ::executorch::runtime::runtime_init();
#if defined(NSX_EXECUTORCH_ENABLE_HELIA_AOT)
  detail::register_helia_aot_backend();
#endif
  BufferDataLoader loader(program_data, program_size);
#if defined(NSX_EXECUTORCH_VERIFY_PROGRAM)
  // NSX_EXECUTORCH_ENABLE_PROGRAM_VERIFICATION builds the flatbuffer
  // verifier, which only executes when requested here; the default argument
  // is Verification::Minimal.
  auto program_result =
      Program::load(&loader, Program::Verification::InternalConsistency);
#else
  auto program_result = Program::load(&loader);
#endif
  if (!program_result.ok()) {
    return fail(Stage::kLoadProgram, program_result.error());
  }
  Program program = std::move(*program_result);

  auto method_name_result = program.get_method_name(0);
  if (!method_name_result.ok()) {
    return fail(Stage::kInspectMethod, method_name_result.error());
  }
  auto meta_result = program.method_meta(*method_name_result);
  if (!meta_result.ok()) {
    return fail(Stage::kInspectMethod, meta_result.error());
  }
  const auto meta = *meta_result;
  if (meta.num_memory_planned_buffers() != 1) {
    return fail(Stage::kMemoryPlan, Error::NotSupported);
  }
  auto planned_size_result = meta.memory_planned_buffer_size(0);
  if (!planned_size_result.ok()) {
    return fail(Stage::kMemoryPlan, planned_size_result.error());
  }
  const std::size_t planned_bytes =
      static_cast<std::size_t>(*planned_size_result);
  if (planned_arena.size < planned_bytes) {
    return fail(Stage::kMemoryPlan, Error::MemoryAllocationFailed, 0, 0,
                planned_bytes);
  }

  MemoryAllocator method_allocator(method_arena.size,
                                   static_cast<std::uint8_t*>(method_arena.data));
  MemoryAllocator temporary_allocator(
      temporary_arena.size, static_cast<std::uint8_t*>(temporary_arena.data));
  Span<std::uint8_t> planned_span(
      static_cast<std::uint8_t*>(planned_arena.data), planned_arena.size);
  Span<std::uint8_t> planned_spans[] = {planned_span};
  HierarchicalAllocator planned_memory(
      Span<Span<std::uint8_t>>(planned_spans, 1));
  MemoryManager memory_manager(
      &method_allocator, &planned_memory, &temporary_allocator);

  const bool profiled =
      profiling != nullptr && profiling->begin_operator != nullptr;
  OperatorEventTracer event_tracer(
      profiling,
      profiled ? find_execution_plan(program_data, *method_name_result) : nullptr);
#if defined(NSX_EXECUTORCH_ENABLE_HELIA_AOT)
  const unsigned helia_aot_misses = nsx_helia_aot_missed_while_full();
#endif
  auto method_result = program.load_method(
      *method_name_result, &memory_manager, profiled ? &event_tracer : nullptr);
  if (!method_result.ok()) {
#if defined(NSX_EXECUTORCH_ENABLE_HELIA_AOT)
    // Modules register from constructors, before anything can report that the
    // registry was full, and logging is compiled out: say so here instead, but
    // only when this method named a module the registry could not find.
    if (nsx_helia_aot_missed_while_full() != helia_aot_misses) {
      return fail(Stage::kHeliaAotRegistryFull, method_result.error(), 0, 0, planned_bytes);
    }
#endif
    return fail(Stage::kLoadMethod, method_result.error(), 0, 0, planned_bytes);
  }
  Method method = std::move(*method_result);
  if (method.inputs_size() != input_count || method.outputs_size() != output_count) {
    return fail(Stage::kInvalidArgument, Error::InvalidArgument,
                method.inputs_size(), method.outputs_size(), planned_bytes);
  }

  for (std::size_t index = 0; index < input_count; ++index) {
    auto& value = method.mutable_input(index);
    if (!value.isTensor()) {
      return fail(Stage::kInput, Error::InvalidType, input_count, output_count,
                  planned_bytes);
    }
    auto tensor = value.toTensor();
    if (inputs[index].data == nullptr || inputs[index].size < tensor.nbytes() ||
        tensor.mutable_data_ptr() == nullptr) {
      return fail(Stage::kInput, Error::InvalidArgument, input_count,
                  output_count, planned_bytes);
    }
    std::memcpy(tensor.mutable_data_ptr(), inputs[index].data, tensor.nbytes());
  }

  const std::uint32_t execute_start = DWT->CYCCNT;
  const Error execute_error = method.execute();
  const std::uint32_t execution_cycles = DWT->CYCCNT - execute_start;
  if (execute_error != Error::Ok) {
    return fail(Stage::kExecute, execute_error, input_count, output_count,
                planned_bytes, execution_cycles);
  }

  for (std::size_t index = 0; index < output_count; ++index) {
    const auto& value = method.get_output(index);
    if (!value.isTensor()) {
      return fail(Stage::kOutput, Error::InvalidType, input_count, output_count,
                  planned_bytes);
    }
    const auto tensor = value.toTensor();
    if (outputs[index].data == nullptr || outputs[index].size < tensor.nbytes()) {
      outputs[index].size = tensor.nbytes();
      return fail(Stage::kOutput, Error::InvalidArgument, input_count,
                  output_count, planned_bytes);
    }
    std::memcpy(outputs[index].data, tensor.const_data_ptr(), tensor.nbytes());
    outputs[index].size = tensor.nbytes();
  }
  return {Stage::kOk, error_code(Error::Ok), input_count, output_count,
          planned_bytes, execution_cycles};
}

RunResult run_once(
    const void* program_data,
    std::size_t program_size,
    Buffer method_arena,
    Buffer planned_arena,
    Buffer temporary_arena,
    const Buffer* inputs,
    std::size_t input_count,
    Buffer* outputs,
    std::size_t output_count) {
  return run_once_profiled(
      program_data, program_size, method_arena, planned_arena, temporary_arena,
      inputs, input_count, outputs, output_count, nullptr);
}

const char* stage_name(Stage stage) {
  switch (stage) {
    case Stage::kOk: return "ok";
    case Stage::kInvalidArgument: return "invalid_argument";
    case Stage::kLoadProgram: return "load_program";
    case Stage::kInspectMethod: return "inspect_method";
    case Stage::kMemoryPlan: return "memory_plan";
    case Stage::kLoadMethod: return "load_method";
    case Stage::kInput: return "input";
    case Stage::kExecute: return "execute";
    case Stage::kOutput: return "output";
    case Stage::kProfilingUnavailable: return "profiling_unavailable";
    case Stage::kHeliaAotRegistryFull: return "helia_aot_registry_full";
  }
  return "unknown";
}

}  // namespace nsx::executorch
