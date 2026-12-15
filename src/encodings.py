"""Exact affine binary encodings (Appendix A and Appendix B.4.1)."""
from dataclasses import dataclass
from fractions import Fraction
from operator import index


def as_fraction(value):
    """Interpret decimal strings and floats as decimal values, not binary floats."""
    return Fraction(str(value)) if isinstance(value, float) else Fraction(value)


@dataclass(frozen=True)
class BinaryEncoding:
    """Bit order is least significant first: x = offset + step * sum(2**i * d_i)."""
    bits: int
    offset: Fraction
    step: Fraction

    def __post_init__(self):
        if isinstance(self.bits, bool) or not isinstance(self.bits, int) or self.bits < 1:
            raise ValueError("bits must be a positive integer")
        object.__setattr__(self, "offset", as_fraction(self.offset))
        object.__setattr__(self, "step", as_fraction(self.step))
        if self.step == 0:
            raise ValueError("step must be nonzero")

    @classmethod
    def from_spec(cls, spec, bits=None):
        """Read an explicit encoding or derive the step from an interval."""
        if "bits" in spec:
            bits = spec["bits"]
        if bits is None or isinstance(bits, bool) or not isinstance(bits, int) or bits < 1:
            raise ValueError("a positive integer bit count is required")
        if "interval" in spec:
            lower, upper = map(as_fraction, spec["interval"])
            if lower >= upper:
                raise ValueError("interval must be increasing")
            denominator = 2**bits - int(spec["upper_included"])
            return cls(bits, lower, (upper - lower) / denominator)
        return cls(bits, spec["offset"], spec["step"])

    @property
    def size(self):
        return 2**self.bits

    @property
    def weights(self):
        return tuple(self.step * 2**i for i in range(self.bits))

    @property
    def bounds(self):
        last = self.value(self.size - 1)
        return min(self.offset, last), max(self.offset, last)

    def value(self, integer_index):
        integer_index = index(integer_index)
        if not 0 <= integer_index < self.size:
            raise ValueError("index outside encoding")
        return self.offset + self.step * integer_index

    def values(self):
        """Representable values in integer-index order (not sorted by value)."""
        return tuple(self.value(i) for i in range(self.size))

    def bits_at(self, integer_index):
        self.value(integer_index)  # validate index
        return tuple((integer_index >> i) & 1 for i in range(self.bits))

    def decode(self, binary_values):
        binary_values = tuple(binary_values)
        if len(binary_values) != self.bits or any(bit not in (0, 1) for bit in binary_values):
            raise ValueError("expected one binary value per bit")
        return self.offset + sum(w * b for w, b in zip(self.weights, binary_values))

    def index_of(self, value):
        integer_index = (as_fraction(value) - self.offset) / self.step
        if integer_index.denominator != 1 or not 0 <= integer_index < self.size:
            raise ValueError("value is not representable")
        return int(integer_index)


def individual_encoding(config, quantity, bits):
    return BinaryEncoding.from_spec(config["individual_losses"]["encodings"][quantity], bits)


def parameter_encoding(config, name):
    for spec in config["training"]["parameter_encodings"]:
        if spec["name"] == name:
            return BinaryEncoding.from_spec(spec)
    raise KeyError(name)


def training_auxiliary_encoding(config, loss, parameter_bits):
    spec = config["training"]["nonnegative_auxiliary_encodings"][str(parameter_bits)][loss]
    return BinaryEncoding.from_spec(spec)


def common_parameter_values(first, second):
    """Select the finer grid within the overlap of the two native intervals."""
    lower = max(first.bounds[0], second.bounds[0])
    upper = min(first.bounds[1], second.bounds[1])
    return tuple(v for v in second.values() if lower <= v <= upper)
