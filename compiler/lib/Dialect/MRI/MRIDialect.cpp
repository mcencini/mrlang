#include "mrlang/Dialect/MRI/MRIDialect.h"
#include "mrlang/Dialect/MRI/MRIOps.h"
#include "mrlang/Dialect/MRI/Slab.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace mrlang::mri;

#include "mrlang/Dialect/MRI/MRIOpsDialect.cpp.inc"

#define GET_TYPEDEF_CLASSES
#include "mrlang/Dialect/MRI/MRIOpsTypes.cpp.inc"

#define GET_OP_CLASSES
#include "mrlang/Dialect/MRI/MRIOps.cpp.inc"

void MRIDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "mrlang/Dialect/MRI/MRIOps.cpp.inc"
      >();
  addTypes<
#define GET_TYPEDEF_LIST
#include "mrlang/Dialect/MRI/MRIOpsTypes.cpp.inc"
      >();
}

bool mrlang::mri::compatible(RankedTensorType a, RankedTensorType b) {
  if (a.getElementType() != b.getElementType() || a.getRank() != b.getRank())
    return false;
  for (auto [x, y] : llvm::zip(a.getShape(), b.getShape()))
    if (x != y && !ShapedType::isDynamic(x) && !ShapedType::isDynamic(y))
      return false;
  return true;
}

//===----------------------------------------------------------------------===//
// mri.multiply
//===----------------------------------------------------------------------===//

LogicalResult MultiplyOp::verify() {
  RankedTensorType domain = getType().getDomain();
  RankedTensorType codomain = getType().getCodomain();
  auto weights = cast<RankedTensorType>(getWeights().getType());
  Type elem = codomain.getElementType();

  if (domain.getElementType() != elem)
    return emitOpError("domain and codomain must have one element type");
  if (codomain.getRank() < domain.getRank())
    return emitOpError("codomain has fewer dimensions than the domain");
  auto tail = codomain.getShape().take_back(domain.getRank());
  if (!compatible(domain, RankedTensorType::get(tail, elem)))
    return emitOpError("the trailing dimensions of the codomain ")
           << codomain << " do not match the domain " << domain;

  Type welem = weights.getElementType();
  auto complexElem = dyn_cast<ComplexType>(elem);
  auto real =
      dyn_cast<FloatType>(complexElem ? complexElem.getElementType() : elem);
  if (!real)
    return emitOpError("data must have floating-point real components");

  auto complexWeight = dyn_cast<ComplexType>(welem);
  auto stored = dyn_cast<FloatType>(
      complexWeight ? complexWeight.getElementType() : welem);
  ArrayRef<int64_t> wshape = weights.getShape();
  if (getPairs()) {
    if (!complexElem || complexWeight || !stored)
      return emitOpError("`pairs` stores complex weights in a real type and "
                         "needs complex data");
    if (wshape.empty() || wshape.back() != 2)
      return emitOpError("`pairs` needs weights with a trailing dimension of "
                         "size two (re, im)");
    wshape = wshape.drop_back();
  } else if (!stored || (complexWeight && !complexElem)) {
    return emitOpError("weights of element type ")
           << welem << " cannot multiply data of element type " << elem;
  }
  // LowerToLinalg's widen emits extf or truncf for distinct types.
  // Neither converts between formats of the same width (e.g. f16 and bf16).
  if (stored != real && stored.getWidth() == real.getWidth())
    return emitOpError("cannot convert between distinct floating-point formats "
                       "of the same width: ")
           << stored << " and " << real;

  // `each` divides the aligned input size by the second weight size.
  // The component axis of paired storage is not a logical weight axis.
  if (getEach() && (wshape.size() < 2 || wshape[1] == 0 ||
                    static_cast<int64_t>(wshape.size()) > domain.getRank() + 1))
    return emitOpError("`each` needs a nonempty second weight axis aligned "
                       "with a domain axis");
  if (static_cast<int64_t>(wshape.size()) > codomain.getRank())
    return emitOpError("weights have more dimensions than the codomain");
  auto aligned = codomain.getShape().take_back(wshape.size());
  for (size_t j = 0; j < wshape.size(); ++j) {
    auto w = wshape[j], c = aligned[j];
    if (ShapedType::isDynamic(w) || ShapedType::isDynamic(c))
      continue;
    if (getEach() && j == 1) {
      if (c % w)
        return emitOpError("second weight axis must divide the grouped extent");
    } else if (w != 1 && w != c) {
      return emitOpError("weights ")
             << weights << " do not broadcast to the codomain " << codomain;
    }
  }
  return success();
}

//===----------------------------------------------------------------------===//
// mri.fft
//===----------------------------------------------------------------------===//

LogicalResult FFTOp::verify() {
  RankedTensorType domain = getType().getDomain();
  if (domain != getType().getCodomain())
    return emitOpError("domain and codomain must be the same type");
  if (!isa<ComplexType>(domain.getElementType()))
    return emitOpError("needs complex data");
  if (getAxes().empty())
    return emitOpError("needs at least one axis");
  llvm::SmallDenseSet<int64_t> seen;
  for (int64_t axis : getAxes()) {
    if (axis < 0 || axis >= domain.getRank())
      return emitOpError("axis ") << axis << " is out of range for " << domain;
    if (!seen.insert(axis).second)
      return emitOpError("axis ") << axis << " is given twice";
  }
  return success();
}

//===----------------------------------------------------------------------===//
// mri.ramp
//===----------------------------------------------------------------------===//

LogicalResult ExpandOp::verify() {
  auto core = cast<RankedTensorType>(getCore().getType());
  auto result = cast<RankedTensorType>(getResult().getType());
  const int64_t rank = core.getRank(), count = getBy().size();
  if (count == 0 || count > rank || result.getRank() != rank ||
      result.getElementType() != core.getElementType())
    return emitOpError("needs a matrix for one or more of the last axes of ")
           << core << ", and a result of its rank and element type, not " << result;
  for (Value v : getBy()) {
    auto type = cast<RankedTensorType>(v.getType());
    if (type.getRank() != 2 || type.getElementType() != core.getElementType())
      return emitOpError("a matrix is of rank two and of the core's element type, not ") << type;
  }
  return success();
}

LogicalResult RampOp::verify() {
  RankedTensorType domain = getType().getDomain();
  if (domain != getType().getCodomain())
    return emitOpError("domain and codomain must be the same type");
  if (!isa<ComplexType>(domain.getElementType()))
    return emitOpError("needs complex data");
  const int64_t rank = domain.getRank(), axis = getAxis();
  if (rank < 3 || axis < rank - 3 || axis >= rank)
    return emitOpError("needs one of the last three axes of ") << domain << ", not " << axis;
  auto numbers = cast<RankedTensorType>(getNumbers().getType());
  const int64_t lead = numbers.getRank() - 1;
  if (lead < 0 || lead > std::min<int64_t>(1, rank - 3) || !numbers.getElementType().isF64() ||
      (!numbers.isDynamicDim(lead) && numbers.getDimSize(lead) != 3))
    return emitOpError("needs three f64 (lo, hi, moved), or these for each array of ")
           << domain << ", not " << numbers;
  return success();
}

#ifndef MRLANG_OPERATORS_ONLY
LogicalResult DualRampOp::verify() {
  RankedTensorType domain = getType().getDomain();
  if (domain != getType().getCodomain() || !isa<ComplexType>(domain.getElementType()))
    return emitOpError("needs complex data of one type, not ") << getType();
  const int64_t rank = domain.getRank(), axis = getAxis();
  if (rank < 4 || axis < rank - 3 || axis >= rank)
    return emitOpError("needs pairs in front of three axes, and one of these, not ")
           << axis << " of " << domain;
  for (Value v : {getNumbers(), getBy()}) {
    auto type = cast<RankedTensorType>(v.getType());
    if (type.getRank() != 1 || !type.getElementType().isF64() ||
        (!type.isDynamicDim(0) && type.getDimSize(0) != 3))
      return emitOpError("needs three f64 (lo, hi, moved), not ") << type;
  }
  return success();
}

LogicalResult LinesOp::verify() {
  RankedTensorType domain = getType().getDomain(), codomain = getType().getCodomain();
  if (domain.getRank() < 3 || codomain.getRank() != domain.getRank() - 1 ||
      domain.getElementType() != codomain.getElementType() || !isa<ComplexType>(domain.getElementType()))
    return emitOpError("needs complex data (.., partitions, ny, x) as (.., lines, x), not ") << getType();
  auto at = cast<RankedTensorType>(getAt().getType()), weights = cast<RankedTensorType>(getWeights().getType());
  if (at.getRank() != 1 || !at.getElementType().isInteger(32))
    return emitOpError("needs an i32 place for each line, not ") << at;
  if (weights.getRank() != 1 || weights.getElementType() != domain.getElementType())
    return emitOpError("needs a complex weight for each line, not ") << weights;
  return success();
}
#endif

//===----------------------------------------------------------------------===//
// mri.pad
//===----------------------------------------------------------------------===//

LogicalResult PadOp::verify() {
  RankedTensorType domain = getType().getDomain();
  RankedTensorType codomain = getType().getCodomain();
  if (domain.getRank() != codomain.getRank() ||
      domain.getElementType() != codomain.getElementType())
    return emitOpError("domain and codomain must agree in rank and element type");
  if (static_cast<int64_t>(getSizes().size()) != 2 * domain.getRank())
    return emitOpError("needs the ")
           << domain.getRank() << " domain sizes followed by the "
           << domain.getRank() << " codomain sizes";
  if (getCorner() && getWraps())
    return emitOpError("has its zeros in one place: corner or wraps");
  return success();
}

//===----------------------------------------------------------------------===//
// mri.grid
//===----------------------------------------------------------------------===//

LogicalResult GridOp::verify() {
  RankedTensorType domain = getType().getDomain();
  RankedTensorType codomain = getType().getCodomain();
  auto weights = cast<RankedTensorType>(getWeights().getType());
  const int64_t lead = getRows() ? 2 : 1;
  if (weights.getRank() != 1 || weights.getElementType() != codomain.getElementType() ||
      codomain.getRank() != 2 || domain.getRank() != 3 + lead ||
      domain.getElementType() != codomain.getElementType())
    return emitOpError("needs (coils, z, y, x) to (coils, samples) and weights (samples), with "
                       "rows (coils, coefficients, z, y, x)");
  if (getRows()) {
    auto rows = cast<RankedTensorType>(getRows().getType());
    if (rows.getRank() != 2 || rows.getElementType() != codomain.getElementType())
      return emitOpError("needs rows (coefficients, parts) of the data's type");
  }
  return success();
}

//===----------------------------------------------------------------------===//
// mri.fold
//===----------------------------------------------------------------------===//

LogicalResult FoldOp::verify() {
  RankedTensorType domain = getType().getDomain();
  RankedTensorType codomain = getType().getCodomain();
  auto to = cast<RankedTensorType>(getTo().getType());
  auto from = cast<RankedTensorType>(getFrom().getType());
  auto phases = cast<RankedTensorType>(getPhases().getType());
  int64_t rank = domain.getRank(), axis = getAxis(), grid = phases.getRank();
  if (codomain.getRank() != rank ||
      domain.getElementType() != codomain.getElementType())
    return emitOpError("domain and codomain must agree in rank and element type");
  if (grid < 1 || grid > 2)
    return emitOpError("folds 1 or 2 axes, not ") << grid;
  if (axis < 0 || axis + grid > rank)
    return emitOpError("axis ") << axis << " is out of range";
  if (!to.getElementType().isInteger(32) || !from.getElementType().isInteger(32))
    return emitOpError("the tables hold 32-bit integers");
  if (to.getRank() != grid + 2 || from.getRank() != grid + 1)
    return emitOpError("needs tables of ranks ")
           << grid + 2 << " and " << grid + 1 << " for " << grid << " axes";
  return success();
}

//===----------------------------------------------------------------------===//
// mri.mix
//===----------------------------------------------------------------------===//

LogicalResult MixOp::verify() {
  RankedTensorType domain = getType().getDomain();
  RankedTensorType codomain = getType().getCodomain();
  auto weights = cast<RankedTensorType>(getWeights().getType());
  int64_t rank = domain.getRank(), axis = getAxis();
  if (codomain.getRank() != rank ||
      domain.getElementType() != codomain.getElementType())
    return emitOpError("domain and codomain must agree in rank and element type");
  if (axis < 0 || axis >= rank)
    return emitOpError("axis ") << axis << " is out of range";
  const int64_t over = getOver();
  if (over < 0 || over > axis || (over && getPacked()))
    return emitOpError("a dense matrix varies over at most the axes before its own");
  int64_t matrix = (getPacked() ? 1 : 2) + over;
  if (getPlaces()) {
    auto places = cast<RankedTensorType>(getPlaces().getType());
    if (!getPacked() || weights.getRank() != 2)
      return emitOpError("places go with a packed matrix of (entries, kept)");
    if (!places.getElementType().isInteger(32) || places.getRank() < 1 ||
        places.getRank() > rank - axis - 1)
      return emitOpError("places are 32-bit integers over at most the "
                         "dimensions after the axis");
    if (getRuns() && !places.isDynamicDim(places.getRank() - 1) &&
        places.getDimSize(places.getRank() - 1) != 2)
      return emitOpError("runs are two numbers a line");
  } else if (getRuns()) {
    return emitOpError("runs are a table of places");
  } else if (weights.getRank() < matrix ||
             weights.getRank() - matrix > rank - axis - 1)
    return emitOpError("weights need the matrix dimensions first and at "
                       "most the dimensions after the axis");
  if (int64_t how = getMirrored();
      how && ((how & ~6) != 1 || getPacked() || over || weights.getRank() != 2 ||
              isa<ComplexType>(weights.getElementType())))
    return emitOpError("a mirrored matrix is one real matrix, and 1 + 2 + 4 say where "
                       "its middles are");
  if (getPacked() && !domain.isDynamicDim(axis) && !codomain.isDynamicDim(axis) &&
      domain.getDimSize(axis) != codomain.getDimSize(axis))
    return emitOpError("a packed matrix is square");
  for (int64_t d = 0; d < rank; ++d)
    if (d != axis && !domain.isDynamicDim(d) && !codomain.isDynamicDim(d) &&
        domain.getDimSize(d) != codomain.getDimSize(d))
      return emitOpError("domain and codomain differ away from the axis");
  return success();
}

//===----------------------------------------------------------------------===//
// mri.joint
//===----------------------------------------------------------------------===//

LogicalResult JointOp::verify() {
  RankedTensorType domain = getType().getDomain();
  RankedTensorType codomain = getType().getCodomain();
  int64_t space = domain.getRank() - 1;
  if (space < 1 || codomain.getRank() != space + 2 ||
      domain.getElementType() != codomain.getElementType())
    return emitOpError("goes from (parameters + coils, grid) to (coils, images, grid)");
  if (cast<RankedTensorType>(getJac().getType()).getRank() != space + 2 ||
      cast<RankedTensorType>(getImages().getType()).getRank() != space + 1 ||
      cast<RankedTensorType>(getMaps().getType()).getRank() != space + 1)
    return emitOpError("needs a derivative of (images, parameters, grid), images of "
                       "(images, grid) and maps of (coils, grid)");
  return success();
}

//===----------------------------------------------------------------------===//
// mri.dwt
//===----------------------------------------------------------------------===//

LogicalResult DwtOp::verify() {
  RankedTensorType domain = getType().getDomain();
  if (domain != getType().getCodomain())
    return emitOpError("domain and codomain must be the same type");
  auto filters = cast<RankedTensorType>(getFilters().getType());
  if (filters.getRank() != 2 || !isa<FloatType>(filters.getElementType()))
    return emitOpError("the filter bank is a real 2 x L tensor");
  if (static_cast<int64_t>(getExtents().size()) != domain.getRank())
    return emitOpError("needs one block extent per dimension");
  if (getAxis() < 0 || getAxis() >= domain.getRank())
    return emitOpError("axis ") << getAxis() << " is out of range";
  return success();
}

//===----------------------------------------------------------------------===//
// mri.stencil
//===----------------------------------------------------------------------===//

LogicalResult StencilOp::verify() {
  RankedTensorType grid = getType().getCodomain();
  auto given = cast<RankedTensorType>(getGiven().getType());
  auto field = getByWeights() ? given : getType().getDomain();
  auto weights = getByWeights() ? getType().getDomain() : given;
  auto routes = getRoutes();
  unsigned leading = routes ? 1 : 0;
  if (!grid.hasStaticShape() || !field.hasStaticShape() ||
      grid.getRank() <= leading || grid.getRank() != field.getRank() ||
      grid.getElementType() != field.getElementType() ||
      llvm::is_contained(grid.getShape(), 0) ||
      llvm::is_contained(field.getShape(), 0))
    return emitOpError("needs matching nonempty static grids");
  Type elem = grid.getElementType();
  auto complex = dyn_cast<ComplexType>(elem);
  Type real = complex ? complex.getElementType() : elem;
  if (!real.isF32() && !real.isF64())
    return emitOpError("needs real or complex f32 or f64 data");
  if (weights.getElementType() != elem && weights.getElementType() != real)
    return emitOpError("weights must match the field or its real component");
  size_t rank = grid.getRank() - leading;
  auto strides = getStrides();
  if (strides && strides->size() != rank)
    return emitOpError("needs one stride per spatial axis");
  for (size_t a = 0; a < rank; ++a) {
    int64_t s = strides ? (*strides)[a] : 1;
    if (s <= 0)
      return emitOpError("needs positive strides");
    if (grid.getDimSize(a + leading) !=
        1 + (field.getDimSize(a + leading) - 1) / s)
      return emitOpError("output must match the decimated input grid");
  }
  if (getPeriodic().size() != rank)
    return emitOpError("needs one periodic flag per grid axis");
  if (auto clamp = getClamp()) {
    if (clamp->size() != rank)
      return emitOpError("needs one clamp flag per grid axis");
    for (auto [wrap, extend] : llvm::zip(getPeriodic(), *clamp))
      if (wrap && extend)
        return emitOpError("an axis cannot be both periodic and clamped");
  }
  if (getOffsets().empty() || getOffsets().size() % rank)
    return emitOpError("needs complete nonempty offset vectors");
  if (!getFactor().empty() != getFactorOffsets().has_value())
    return emitOpError("needs factor and factor_offsets together");
  size_t terms = getOffsets().size() / rank;
  if (auto active = getActiveTerms(); active && active->size() != terms)
    return emitOpError("needs one active flag per term");
  auto channels = getFactorChannels();
  if (channels && (getFactor().empty() || channels->size() % terms ||
                   channels->size() / terms != getFactor().size()))
    return emitOpError("needs one channel per factor and term");
  if (auto offsets = getFactorOffsets()) {
    if (offsets->size() % getOffsets().size() ||
        offsets->size() / getOffsets().size() != getFactor().size())
      return emitOpError("each factor needs one offset per term");
    for (auto [j, z] : llvm::enumerate(getFactor())) {
      auto type = cast<RankedTensorType>(z.getType());
      if (!channels || !routes) {
        if (type != field)
          return emitOpError("each factor needs the field type");
      } else if (type.getRank() != field.getRank() ||
                 type.getDimSize(0) <= 0 || type.getElementType() != elem ||
                 type.getShape().drop_front() != field.getShape().drop_front()) {
        return emitOpError("each routed factor needs the field grid and element type");
      }
      if (channels) {
        int64_t extent = routes ? type.getDimSize(0) : 1;
        for (auto c : channels->slice(j * terms, terms))
          if (c < -1 || c >= extent)
            return emitOpError("factor channel outside its declared extent");
      }
    }
  }
  if (!weights.getRank() || weights.getDimSize(0) <= 0 ||
      (weights.getRank() != 1 &&
       weights.getShape().drop_front() != grid.getShape().drop_front(leading)))
    return emitOpError("weights must have shape (slots) or (slots, grid)");
  if (!routes) {
    if (weights.getDimSize(0) != static_cast<int64_t>(terms))
      return emitOpError("weights must have shape (terms) or (terms, grid)");
  } else {
    if (routes->size() != 3 * terms)
      return emitOpError("needs one output, input and slot triple per offset");
    for (size_t t = 0; t < terms; ++t) {
      auto route = routes->slice(3 * t, 3);
      if (route[0] < 0 || route[0] >= grid.getDimSize(0) ||
          route[1] < 0 || route[1] >= field.getDimSize(0) ||
          route[2] < 0 || route[2] >= weights.getDimSize(0))
        return emitOpError("channel or slot outside its declared extent");
    }
  }
  return success();
}

//===----------------------------------------------------------------------===//
// mri.grad
//===----------------------------------------------------------------------===//

LogicalResult GradOp::verify() {
  RankedTensorType domain = getType().getDomain();
  RankedTensorType codomain = getType().getCodomain();
  if (codomain.getRank() != domain.getRank() + 1 ||
      domain.getElementType() != codomain.getElementType())
    return emitOpError("the codomain has the domain's element type and one "
                       "more leading dimension");
  if (getAxes().empty())
    return emitOpError("needs at least one axis");
  if (!codomain.isDynamicDim(0) &&
      codomain.getDimSize(0) != static_cast<int64_t>(getAxes().size()))
    return emitOpError("the leading codomain dimension must have one entry "
                       "per axis");
  for (int64_t axis : getAxes())
    if (axis < 0 || axis >= domain.getRank())
      return emitOpError("axis ") << axis << " is out of range";
  return success();
}

LogicalResult EchoesOp::verify() {
  auto shape = [](Value v) { return cast<RankedTensorType>(v.getType()); };
  if (shape(getField()).getRank() != 3 || shape(getRuns()).getRank() != 2 ||
      shape(getRuns()).getDimSize(1) != 3 || shape(getSteps()).getRank() != 1 ||
      shape(getSteps()).getDimSize(0) != 3)
    return emitOpError("needs a field (z, y, x), runs (.., 3) and 3 steps");
  auto weights = shape(getWeights());
  if (weights.getRank() != 2 || (!weights.isDynamicDim(1) && weights.getDimSize(1) % 2))
    return emitOpError("the lines of a run are an even number where it is static");
  LinopType type = getType();
  if (type.getCodomain().getRank() != type.getDomain().getRank() + 1 ||
      type.getDomain().getRank() < 3)
    return emitOpError("takes (.., z, y, x) to (.., z, run, line, x)");
  return success();
}

#ifndef MRLANG_OPERATORS_ONLY
//===----------------------------------------------------------------------===//
// mri.fft_kernel
//===----------------------------------------------------------------------===//

bool FFTKernelOp::bufferizesToMemoryRead(
    OpOperand &, const bufferization::AnalysisState &) {
  return true;
}

bool FFTKernelOp::bufferizesToMemoryWrite(
    OpOperand &, const bufferization::AnalysisState &) {
  return true;
}

bufferization::AliasingValueList
FFTKernelOp::getAliasingValues(OpOperand &,
                               const bufferization::AnalysisState &) {
  return {{getResult(), bufferization::BufferRelation::Equivalent}};
}

LogicalResult
FFTKernelOp::bufferize(RewriterBase &rewriter,
                       const bufferization::BufferizationOptions &options) {
  FailureOr<Value> buffer =
      bufferization::getBuffer(rewriter, getInput(), options);
  if (failed(buffer))
    return failure();
  rewriter.create<FFTKernelBufferOp>(getLoc(), *buffer, getAxes(),
                                     getInverse(), getCentered(),
                                     getNormalized());
  bufferization::replaceOpWithBufferizedValues(rewriter, getOperation(),
                                               *buffer);
  return success();
}

//===----------------------------------------------------------------------===//
// mri.dwt_kernel
//===----------------------------------------------------------------------===//

bool DwtKernelOp::bufferizesToMemoryRead(
    OpOperand &, const bufferization::AnalysisState &) {
  return true;
}

bool DwtKernelOp::bufferizesToMemoryWrite(
    OpOperand &operand, const bufferization::AnalysisState &) {
  return operand.get() == getInput();
}

bufferization::AliasingValueList
DwtKernelOp::getAliasingValues(OpOperand &operand,
                               const bufferization::AnalysisState &) {
  if (operand.get() != getInput())
    return {};
  return {{getResult(), bufferization::BufferRelation::Equivalent}};
}

LogicalResult
DwtKernelOp::bufferize(RewriterBase &rewriter,
                       const bufferization::BufferizationOptions &options) {
  FailureOr<Value> buffer =
      bufferization::getBuffer(rewriter, getInput(), options);
  FailureOr<Value> filters =
      bufferization::getBuffer(rewriter, getFilters(), options);
  if (failed(buffer) || failed(filters))
    return failure();
  rewriter.create<DwtKernelBufferOp>(getLoc(), *buffer, *filters, getExtents(),
                                     getAxis(), getTranspose());
  bufferization::replaceOpWithBufferizedValues(rewriter, getOperation(),
                                               *buffer);
  return success();
}

//===----------------------------------------------------------------------===//
// mri.echoes_kernel
//===----------------------------------------------------------------------===//

bool EchoesKernelOp::bufferizesToMemoryRead(
    OpOperand &operand, const bufferization::AnalysisState &) {
  return operand.get() != getInto();
}

bool EchoesKernelOp::bufferizesToMemoryWrite(
    OpOperand &operand, const bufferization::AnalysisState &) {
  return operand.get() == getInto();
}

bufferization::AliasingValueList
EchoesKernelOp::getAliasingValues(OpOperand &operand,
                                  const bufferization::AnalysisState &) {
  if (operand.get() != getInto())
    return {};
  return {{getResult(), bufferization::BufferRelation::Equivalent}};
}

LogicalResult
EchoesKernelOp::bufferize(RewriterBase &rewriter,
                          const bufferization::BufferizationOptions &options) {
  SmallVector<Value> buffers;
  Value into;
  for (Value v : getOperands()) {
    if (v == getFolds()) {
      buffers.push_back(v);
      continue;
    }
    FailureOr<Value> buffer = bufferization::getBuffer(rewriter, v, options);
    if (failed(buffer))
      return failure();
    buffers.push_back(*buffer);
    if (v == getInto())
      into = *buffer;
  }
  rewriter.create<EchoesKernelBufferOp>(getLoc(), TypeRange(), buffers,
                                        getOperation()->getAttrs());
  bufferization::replaceOpWithBufferizedValues(rewriter, getOperation(), into);
  return success();
}
#endif // MRLANG_OPERATORS_ONLY

//===----------------------------------------------------------------------===//
// mri.adjoint, mri.apply
//===----------------------------------------------------------------------===//

LogicalResult AdjointOp::inferReturnTypes(
    MLIRContext *, std::optional<Location>, ValueRange operands,
    DictionaryAttr, OpaqueProperties, RegionRange,
    SmallVectorImpl<Type> &inferred) {
  auto type = cast<LinopType>(operands[0].getType());
  inferred.push_back(LinopType::get(type.getContext(), type.getCodomain(), type.getDomain()));
  return success();
}

LogicalResult ApplyOp::inferReturnTypes(
    MLIRContext *, std::optional<Location>, ValueRange operands,
    DictionaryAttr, OpaqueProperties, RegionRange,
    SmallVectorImpl<Type> &inferred) {
  inferred.push_back(cast<LinopType>(operands[0].getType()).getCodomain());
  return success();
}

LogicalResult ApplyOp::verify() {
  RankedTensorType domain = cast<LinopType>(getOp().getType()).getDomain();
  auto input = cast<RankedTensorType>(getInput().getType());
  if (!compatible(input, domain))
    return emitOpError("input of type ")
           << input << " is not in the operator's domain " << domain;
  return success();
}

//===----------------------------------------------------------------------===//
// mri.compose
//===----------------------------------------------------------------------===//

LogicalResult EachOp::verify() {
  auto slab = getSlab();
  if (!slab)
    return success(); // the independent batch-term form
  if (slab->size() != 3 || !getAlong().empty() || getOf().empty())
    return emitOpError("expected count, first and last with a slab body only");
  std::vector<mrlang::slabs::Factor> order;
  auto type = getType().getDomain();
  for (Value v : llvm::reverse(getOf())) {
    if (!slabFactor(v, order.emplace_back()))
      return emitOpError("expected static factors with restriction capabilities");
    auto f = cast<LinopType>(v.getType());
    if (type != f.getDomain())
      return emitOpError("incompatible slab input");
    type = f.getCodomain();
  }
  if (type != getType().getCodomain())
    return emitOpError("incompatible slab output");
  if (!mrlang::slabs::admitted(order, 0, order.size(), (*slab)[1], (*slab)[2],
                               (*slab)[0], !getRepeat(), getSum()))
    return emitOpError("invalid slab range, extent or axis transition");
  return success();
}

LogicalResult ComposeOp::inferReturnTypes(
    MLIRContext *, std::optional<Location> location, ValueRange operands,
    DictionaryAttr, OpaqueProperties, RegionRange,
    SmallVectorImpl<Type> &inferred) {
  if (operands.empty())
    return emitOptionalError(location, "mri.compose needs at least one factor");
  auto first = cast<LinopType>(operands.front().getType());
  auto last = cast<LinopType>(operands.back().getType());
  inferred.push_back(LinopType::get(first.getContext(), last.getDomain(), first.getCodomain()));
  return success();
}

LogicalResult ComposeOp::verify() {
  // Each factor must accept what the factor to its right produces.
  for (unsigned i = 0, e = getFactors().size(); i + 1 < e; ++i) {
    auto left = cast<LinopType>(getFactors()[i].getType());
    auto right = cast<LinopType>(getFactors()[i + 1].getType());
    if (!compatible(right.getCodomain(), left.getDomain()))
      return emitOpError("factor ")
             << i + 1 << " produces " << right.getCodomain() << " but factor "
             << i << " expects " << left.getDomain();
  }
  return success();
}

namespace {
/// compose(a, compose(b, c), d) -> compose(a, b, c, d);  compose(a) -> a.
struct FlattenCompose : OpRewritePattern<ComposeOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(ComposeOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getFactors().size() == 1) {
      rewriter.replaceOp(op, op.getFactors().front());
      return success();
    }
    SmallVector<Value> flat;
    bool changed = false;
    for (Value factor : op.getFactors()) {
      if (auto inner = factor.getDefiningOp<ComposeOp>()) {
        flat.append(inner.getFactors().begin(), inner.getFactors().end());
        changed = true;
      } else {
        flat.push_back(factor);
      }
    }
    if (!changed)
      return failure();
    rewriter.replaceOpWithNewOp<ComposeOp>(op, flat);
    return success();
  }
};

/// adjoint(adjoint(a)) -> a.
struct DoubleAdjoint : OpRewritePattern<AdjointOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AdjointOp op,
                                PatternRewriter &rewriter) const override {
    auto inner = op.getInput().getDefiningOp<AdjointOp>();
    if (!inner)
      return failure();
    rewriter.replaceOp(op, inner.getInput());
    return success();
  }
};

/// adjoint(compose(a, b)) -> compose(adjoint(b), adjoint(a)).
struct AdjointOfCompose : OpRewritePattern<AdjointOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AdjointOp op,
                                PatternRewriter &rewriter) const override {
    auto inner = op.getInput().getDefiningOp<ComposeOp>();
    if (!inner)
      return failure();
    SmallVector<Value> reversed;
    for (Value factor : llvm::reverse(inner.getFactors()))
      reversed.push_back(
          rewriter.create<AdjointOp>(op.getLoc(), factor).getResult());
    rewriter.replaceOpWithNewOp<ComposeOp>(op, reversed);
    return success();
  }
};
} // namespace

LogicalResult SumOp::verify() {
  if (getTerms().empty() || getRe().size() != getTerms().size() ||
      getIm().size() != getTerms().size())
    return emitOpError("has a number for each of its terms");
  return success();
}

void ComposeOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                            MLIRContext *context) {
  results.add<FlattenCompose>(context);
}

void AdjointOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                            MLIRContext *context) {
  results.add<DoubleAdjoint, AdjointOfCompose>(context);
}

#ifndef MRLANG_OPERATORS_ONLY
//===----------------------------------------------------------------------===//
// mri.epg
//===----------------------------------------------------------------------===//

LogicalResult EPGOp::verify() {
  bool derivatives = !getWrt().empty();
  if (int64_t n = getSpread();
      n && ((n != 4 && n != 8 && n != 16 && n != 32) || getCapacity() < 1 ||
            getCapacity() % n))
    return emitOpError("`spread` divides a warp and the capacity");
  if (getDataRe() && (getJacobian() || getProjected()))
    return emitOpError("`fit` keeps no jacobian and compares samples, not their "
                       "projection");
  if (!getDataRe() && derivatives != static_cast<bool>(getJacobian()))
    return emitOpError("needs a jacobian buffer exactly when `wrt` names a property");
  int64_t last = -1;
  for (int64_t p : getWrt()) {
    if (p <= last || p > 9)
      return emitOpError("`wrt` lists properties 0 (T1), 1 (T2), 2 (B1), "
                         "3 (B0), 4 (inversion efficiency), 5 (T2'), "
                         "6 (diffusion), 7, 8 (of `pools`) and 9 (velocity) "
                         "in increasing order");
    if (getExchange() ? p < 2 : p == 7 || p == 8)
      return emitOpError("derivatives 7 and 8 are those of `pools`, which "
                         "take the place of T1 and T2");
    if (p == 2 && !getB1())
      return emitOpError("a derivative by B1 needs a B1 map");
    if (p >= 3 && p <= 5 && !getB0())
      return emitOpError("a derivative by a field property needs `field`");
    if (p == 6 && !getDiffusion())
      return emitOpError("a derivative by diffusion needs its map");
    if (p == 9 && !getVelocity())
      return emitOpError("a derivative by the velocity needs `flow`");
    last = p;
  }
  if (getB0() && !getB1())
    return emitOpError("`field` needs a B1 map");
  if (getVelocity() && (!getB0() || !getPhased()))
    return emitOpError("`flow` needs `field` and `phased`");
  if (getProfile() && (!getB0() || !getPhased()))
    return emitOpError("`profile` needs `field` and `phased`");
  if (getShims() && !getProfile())
    return emitOpError("`shims` needs `profile`");
  if (getExchange() && (!getB0() || getPools() < 1 ||
                        getPools() + getSemisolid() < 2 ||
                        (getPools() > 1 && !getPhased())))
    return emitOpError("`pools` needs `field`, at least two pools and, with "
                       "two that precess, `phased`");
  if (getDipolar() && !getSemisolid())
    return emitOpError("`dipolar` order is that of a `semisolid` pool");
  if (getFormed() && (!getExchange() || getPools() > 2 || getDiffusion() ||
                      getVelocity()))
    return emitOpError("`formed` needs `pools`, at most one of which "
                       "exchanges and precesses beside the free water, and "
                       "takes neither `diffusion` nor `flow`");
  if (getPeriod() &&
      (getCapacity() != 1 || getExchange() || getDataRe() || getTotals()))
    return emitOpError("`repeated` takes one order and one pool, and neither `fit` "
                       "nor `back`");
  Type real = cast<MemRefType>(getT1().getType()).getElementType();
  if (!isa<FloatType>(real))
    return emitOpError("tissue maps must be real");
  auto check = [&](Value v, int64_t rank, Type elem, StringRef what) -> LogicalResult {
    auto type = cast<MemRefType>(v.getType());
    if (type.getRank() != rank || type.getElementType() != elem)
      return emitOpError() << what << " must have " << rank
                           << " dimensions of " << elem << ", not " << type;
    return success();
  };
  // At several positions across the slice, which orders in registers allow.
  bool averaged = getProfile() && getCapacity() > 0 &&
                  cast<MemRefType>(getProfile().getType()).getRank() == 4;
  if (averaged && failed(check(getProfile(), 4, real, "profile")))
    return failure();
  Type i32 = IntegerType::get(getContext(), 32);
  if (failed(check(getPulseInts(), 2, i32, "pulse_ints")) ||
      failed(check(getPulseValues(), 2, real, "pulse_values")) ||
      failed(check(getSampleInts(), 2, i32, "sample_ints")) ||
      failed(check(getSampleTimes(), 2, real, "sample_times")) ||
      failed(check(getFactors(), 3, real, "factors")) ||
      failed(check(getT2(), 1, real, "t2")) ||
      failed(check(getSignal(), 2, real, "signal")) ||
      (getB1() && failed(check(getB1(), 1, real, "b1"))) ||
      (getB0() && (failed(check(getB0(), 1, real, "b0")) ||
                   failed(check(getEfficiency(), 1, real, "efficiency")) ||
                   failed(check(getT2Prime(), 1, real, "t2_prime")))) ||
      (getExchange() &&
       (failed(check(getExchange(), 3, real, "exchange")) ||
        failed(check(getAbsorption(), 2, real, "absorption")))) ||
      (getProfile() && !averaged && failed(check(getProfile(), 3, real, "profile"))) ||
      (getShims() && failed(check(getShims(), 2, real, "shims"))) ||
      (getDiffusion() && failed(check(getDiffusion(), 1, real, "diffusion"))) ||
      (getVelocity() && failed(check(getVelocity(), 1, real, "velocity"))))
    return failure();
  if (getDataRe()) {
    if (failed(check(getDataRe(), 2, real, "data")) ||
        failed(check(getDataIm(), 2, real, "data")) ||
        failed(check(getGuessRe(), 1, real, "guess")) ||
        failed(check(getGuessIm(), 1, real, "guess")))
      return failure();
  } else if (derivatives && (failed(check(getChain(), 2, real, "chain")) ||
                      failed(check(getJacobian(), 3, real, "jacobian"))))
    return failure();
  if (!getTotals())
    return getByShims() || getByExchange()
               ? emitOpError("`by_shims` and `by_exchange` belong to `back`")
               : LogicalResult::success();
  if (getDataRe() || getProjected() || getSpread() || getFormed() || !getB1())
    return emitOpError("`back` takes the samples themselves and a B1 map, with a "
                       "thread for each voxel and operators that are given");
  if (static_cast<bool>(getShims()) != static_cast<bool>(getByShims()) ||
      static_cast<bool>(getExchange()) != static_cast<bool>(getByExchange()))
    return emitOpError("`back` needs `by_shims` exactly with `shims`, and "
                       "`by_exchange` with `pools`");
  if (failed(check(getTotals(), 2, Float64Type::get(getContext()), "totals")) ||
      failed(check(getByTissue(), 2, real, "by_tissue")) ||
      failed(check(getKept(), 2, real, "kept")) ||
      (getByShims() && failed(check(getByShims(), 2, real, "by_shims"))) ||
      (getByExchange() && failed(check(getByExchange(), 3, real, "by_exchange"))))
    return failure();
  return success();
}
#endif // MRLANG_OPERATORS_ONLY
