# Copyright 2017 The TensorFlow Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Discrete Cosine Transform ops."""
import math as _math
import numbers as _numbers

from tensorflow.python.framework import dtypes as _dtypes
from tensorflow.python.framework import ops as _ops
from tensorflow.python.framework import smart_cond
from tensorflow.python.framework import tensor_shape
from tensorflow.python.ops import array_ops as _array_ops
from tensorflow.python.ops import math_ops as _math_ops
from tensorflow.python.ops.signal import fft_ops
from tensorflow.python.util import dispatch
from tensorflow.python.util.tf_export import tf_export


def _validate_and_normalize_axis(axis, rank):
  """Validates `axis` and normalizes it when `rank` is statically known.

  Args:
    axis: Candidate axis argument supplied to `dct` or `idct`.
    rank: Integer rank of the input tensor, or `None` if unknown statically.

  Returns:
    The normalized non-negative axis when `rank` is known, otherwise the
    validated integer `axis` unchanged.

  Raises:
    ValueError: If `axis` is not an integer (or is a `bool`), or if `rank` is
      known and `axis` is outside `[-rank, rank)`.
  """
  if isinstance(axis, bool) or not isinstance(axis, _numbers.Integral):
    raise ValueError(f"axis must be an integer. Got: {axis!r}")
  axis = int(axis)
  if rank is not None:
    normalized = axis + rank if axis < 0 else axis
    if normalized < 0 or normalized >= rank:
      raise ValueError(
          f"axis {axis} is out of bounds for input with rank {rank}."
      )
    return normalized
  return axis


def _move_axis_to_last(tensor, axis):
  """Transposes `tensor` so `axis` becomes the last dimension.

  For statically known ranks, emits Python list permutations so XLA
  `jit_compile=True` sees static `perm` attributes. For unknown ranks,
  computes permutations dynamically with `tf.rank`/`tf.range`/`tf.concat`.

  Returns:
    A `(transposed_tensor, inverse_perm)` pair where `inverse_perm` is `None`
    when `axis` is already the last dimension.
  """
  rank = tensor.shape.ndims
  if rank is not None:
    normalized_axis = _validate_and_normalize_axis(axis, rank)
    if normalized_axis == rank - 1:
      return tensor, None
    forward_perm = [i for i in range(rank) if i != normalized_axis] + [
        normalized_axis
    ]
    inverse_perm = (
        list(range(normalized_axis))
        + [rank - 1]
        + list(range(normalized_axis, rank - 1))
    )
    return _array_ops.transpose(tensor, perm=forward_perm), inverse_perm
  if axis == -1:
    return tensor, None
  rank_tensor = _array_ops.rank(tensor)
  normalized_axis = (
      axis + rank_tensor if axis < 0 else _ops.convert_to_tensor(axis)
  )
  forward_perm = _array_ops.concat(
      [
          _math_ops.range(0, normalized_axis),
          _math_ops.range(normalized_axis + 1, rank_tensor),
          _array_ops.expand_dims(normalized_axis, 0),
      ],
      axis=0,
  )
  inverse_perm = _array_ops.concat(
      [
          _math_ops.range(0, normalized_axis),
          _array_ops.expand_dims(rank_tensor - 1, 0),
          _math_ops.range(normalized_axis, rank_tensor - 1),
      ],
      axis=0,
  )
  return _array_ops.transpose(tensor, perm=forward_perm), inverse_perm


def _validate_dct_arguments(input_tensor, dct_type, n, axis, norm):
  """Checks that DCT/IDCT arguments are compatible and well formed."""
  # The transform requires at least one axis to operate on, so a scalar has
  # nothing to transform. Without this check the shape lookups, here and in
  # the transform itself, fail with an IndexError from tensor_shape instead
  # of reporting anything the caller can act on.
  input_tensor = _ops.convert_to_tensor(input_tensor)
  rank = input_tensor.shape.ndims
  if rank == 0:
    raise ValueError("Input must have rank at least 1. Got a scalar.")
  normalized_axis = _validate_and_normalize_axis(axis, rank)
  if n is not None and n < 1:
    raise ValueError("n should be a positive integer or None")
  if dct_type not in (1, 2, 3, 4):
    raise ValueError("Types I, II, III and IV (I)DCT are supported.")
  if dct_type == 1:
    if norm == "ortho":
      raise ValueError("Normalization is not supported for the Type-I DCT.")
    if (
        rank is not None
        and input_tensor.shape[normalized_axis] is not None
        and input_tensor.shape[normalized_axis] < 2
    ):
      raise ValueError(
          "Type-I DCT requires the dimension to be greater than one.")
    if n is not None and n < 2:
      raise ValueError(
          "Type-I DCT requires the transform length n to be greater than one."
      )

  if norm not in (None, "ortho"):
    raise ValueError(
        "Unknown normalization. Expected None or 'ortho', got: %s" % norm)


@tf_export("signal.dct", v1=["signal.dct", "spectral.dct"])
@dispatch.add_dispatch_support
def dct(input, type=2, n=None, axis=-1, norm=None, name=None):  # pylint: disable=redefined-builtin
  """Computes the 1D [Discrete Cosine Transform (DCT)][dct] of `input`.

  Types I, II, III and IV are supported.
  Type I is implemented using a length `2N` padded `tf.signal.rfft`.
  Type II is implemented using a length `2N` padded `tf.signal.rfft`, as
   described here: [Type 2 DCT using 2N FFT padded (Makhoul)]
   (https://dsp.stackexchange.com/a/10606).
  Type III is a fairly straightforward inverse of Type II
   (i.e. using a length `2N` padded `tf.signal.irfft`).
   Type IV is calculated through 2N length DCT2 of padded signal and
  picking the odd indices.

  @compatibility(scipy)
  Equivalent to [scipy.fftpack.dct]
   (https://docs.scipy.org/doc/scipy-1.4.0/reference/generated/scipy.fftpack.dct.html)
   for Type-I, Type-II, Type-III and Type-IV DCT.
  @end_compatibility

  Args:
    input: A `float32`/`float64` `Tensor` of rank at least 1 containing the
      signals to take the DCT of.
    type: The DCT type to perform. Must be 1, 2, 3 or 4.
    n: The length of the transform. If `n` is less than the sequence length,
      only the first `n` elements of the sequence are considered for the DCT. If
      `n` is greater than the sequence length, zeros are padded and then the DCT
      is computed as usual.
    axis: The axis to compute the DCT along. Defaults to `-1`.
    norm: The normalization to apply. `None` for no normalization or `'ortho'`
      for orthonormal normalization.
    name: An optional name for the operation.

  Returns:
    A `float32`/`float64` `Tensor` with the same rank as `input`, containing
    the DCT of `input` along `axis`.

  Raises:
    ValueError: If `type` is not `1`, `2`, `3` or `4`, `axis` is not an integer
      or is out of bounds for `input`, `n` is neither `None` nor greater than 0,
      or `norm` is not `None` or `'ortho'`.
    ValueError: If `type` is `1` and `norm` is `'ortho'`.

  [dct]: https://en.wikipedia.org/wiki/Discrete_cosine_transform
  """
  _validate_dct_arguments(input, type, n, axis, norm)
  return _dct_internal(input, type, n, axis, norm, name)


def _dct_internal(input, type=2, n=None, axis=-1, norm=None, name=None):  # pylint: disable=redefined-builtin
  """Computes the 1D Discrete Cosine Transform (DCT) of `input`.

  This internal version of `dct` does not perform any validation and accepts a
  dynamic value for `n` in the form of a rank 0 tensor.

  Args:
    input: A `float32`/`float64` `Tensor` of rank at least 1 containing the
      signals to take the DCT of.
    type: The DCT type to perform. Must be 1, 2, 3 or 4.
    n: The length of the transform. If `n` is less than the sequence length,
      only the first `n` elements of the sequence are considered for the DCT. If
      `n` is greater than the sequence length, zeros are padded and then the DCT
      is computed as usual. Can be an int or rank 0 tensor.
    axis: The axis to compute the DCT along. Defaults to `-1`.
    norm: The normalization to apply. `None` for no normalization or `'ortho'`
      for orthonormal normalization.
    name: An optional name for the operation.

  Returns:
    A `float32`/`float64` `Tensor` with the same rank as `input`, containing
    the DCT of `input` along `axis`.
  """
  with _ops.name_scope(name, "dct", [input]):
    input = _ops.convert_to_tensor(input)
    input, inverse_perm = _move_axis_to_last(input, axis)
    zero = _ops.convert_to_tensor(0.0, dtype=input.dtype)

    if input.shape.ndims is not None:
      seq_len = (
          tensor_shape.dimension_value(input.shape[-1])
          or _array_ops.shape(input)[-1]
      )
    else:
      seq_len = _array_ops.shape(input)[-1]
    if n is not None:

      def truncate_input():
        return input[..., 0:n]

      def pad_input():
        if input.shape.ndims is not None:
          rank = input.shape.ndims
          padding = [[0, 0] for _ in range(rank)]
          padding[rank - 1][1] = n - seq_len
          padding = _ops.convert_to_tensor(padding, dtype=_dtypes.int32)
        else:
          rank = _array_ops.rank(input)
          pad_right = _math_ops.cast(n - seq_len, _dtypes.int32)
          leading = _array_ops.zeros([rank - 1, 2], dtype=_dtypes.int32)
          last = _array_ops.reshape(
              _array_ops.concat(
                  [
                      _array_ops.zeros([1], dtype=_dtypes.int32),
                      _array_ops.expand_dims(pad_right, 0),
                  ],
                  axis=0,
              ),
              [1, 2],
          )
          padding = _array_ops.concat([leading, last], axis=0)
        return _array_ops.pad(input, paddings=padding)

      input = smart_cond.smart_cond(n <= seq_len, truncate_input, pad_input)

    if input.shape.ndims is not None:
      axis_dim = (
          tensor_shape.dimension_value(input.shape[-1])
          or _array_ops.shape(input)[-1]
      )
    else:
      axis_dim = _array_ops.shape(input)[-1]
    axis_dim_float = _math_ops.cast(axis_dim, input.dtype)

    if type == 1:
      dct1_input = _array_ops.concat([input, input[..., -2:0:-1]], axis=-1)
      result = _math_ops.real(fft_ops.rfft(dct1_input))
    elif type == 2:
      scale = 2.0 * _math_ops.exp(
          _math_ops.complex(
              zero, -_math_ops.range(axis_dim_float) * _math.pi * 0.5 /
              axis_dim_float))

      # TODO(rjryan): Benchmark performance and memory usage of the various
      # approaches to computing a DCT via the RFFT.
      result = _math_ops.real(
          fft_ops.rfft(
              input, fft_length=[2 * axis_dim])[..., :axis_dim] * scale)

      if norm == "ortho":
        n1 = 0.5 * _math_ops.rsqrt(axis_dim_float)
        n2 = n1 * _math.sqrt(2.0)
        # Use tf.pad to make a vector of [n1, n2, n2, n2, ...].
        weights = _array_ops.pad(
            _array_ops.expand_dims(n1, 0), [[0, axis_dim - 1]],
            constant_values=n2)
        result *= weights
    elif type == 3:
      if norm == "ortho":
        n1 = _math_ops.sqrt(axis_dim_float)
        n2 = n1 * _math.sqrt(0.5)
        # Use tf.pad to make a vector of [n1, n2, n2, n2, ...].
        weights = _array_ops.pad(
            _array_ops.expand_dims(n1, 0), [[0, axis_dim - 1]],
            constant_values=n2)
        input *= weights
      else:
        input *= axis_dim_float
      scale = 2.0 * _math_ops.exp(
          _math_ops.complex(
              zero,
              _math_ops.range(axis_dim_float) * _math.pi * 0.5 /
              axis_dim_float))
      result = _math_ops.real(
          fft_ops.irfft(
              scale * _math_ops.complex(input, zero),
              fft_length=[2 * axis_dim]))[..., :axis_dim]
    elif type == 4:
      # `input` has already been transposed so the transform axis is last.
      # DCT-2 of 2N length zero-padded signal, unnormalized.
      dct2 = _dct_internal(input, type=2, n=2*axis_dim, axis=-1, norm=None)
      # Get odd indices of DCT-2 of zero padded 2N signal to obtain
      # DCT-4 of the original N length signal.
      result = dct2[..., 1::2]
      if norm == "ortho":
        result *= _math.sqrt(0.5) * _math_ops.rsqrt(axis_dim_float)

    if inverse_perm is not None:
      result = _array_ops.transpose(result, perm=inverse_perm)
    return result


@tf_export("signal.idct", v1=["signal.idct", "spectral.idct"])
@dispatch.add_dispatch_support
def idct(input, type=2, n=None, axis=-1, norm=None, name=None):  # pylint: disable=redefined-builtin
  """Computes the 1D [Inverse Discrete Cosine Transform (DCT)][idct] of `input`.

  Currently Types I, II, III, IV are supported. Type III is the inverse of
  Type II, and vice versa.

  Note that you must re-normalize by 1/(2n) to obtain an inverse if `norm` is
  not `'ortho'`. That is:
  `signal == idct(dct(signal)) * 0.5 / signal.shape[-1]`.
  When `norm='ortho'`, we have:
  `signal == idct(dct(signal, norm='ortho'), norm='ortho')`.

  @compatibility(scipy)
  Equivalent to [scipy.fftpack.idct]
   (https://docs.scipy.org/doc/scipy-1.4.0/reference/generated/scipy.fftpack.idct.html)
   for Type-I, Type-II, Type-III and Type-IV DCT.
  @end_compatibility

  Args:
    input: A `float32`/`float64` `Tensor` of rank at least 1 containing the
      signals to take the IDCT of.
    type: The IDCT type to perform. Must be 1, 2, 3 or 4.
    n: The length of the transform. If `n` is less than the sequence length,
      only the first `n` elements of the sequence are considered for the IDCT.
      If `n` is greater than the sequence length, zeros are padded and then the
      IDCT is computed as usual. If `None` (the default), the sequence length is
      used unchanged.
    axis: The axis to compute the IDCT along. Defaults to `-1`.
    norm: The normalization to apply. `None` for no normalization or `'ortho'`
      for orthonormal normalization.
    name: An optional name for the operation.

  Returns:
    A `float32`/`float64` `Tensor` with the same rank as `input`, containing
    the IDCT of `input` along `axis`.

  Raises:
    ValueError: If `type` is not `1`, `2`, `3` or `4`, `axis` is not an integer
      or is out of bounds for `input`, `n` is neither `None` nor greater than 0,
      or `norm` is not `None` or `'ortho'`.
    ValueError: If `type` is `1` and `norm` is `'ortho'`, or `type` is `1`
      and `n` is less than 2.

  [idct]:
  https://en.wikipedia.org/wiki/Discrete_cosine_transform#Inverse_transforms
  """
  # The actual implementation routes through `_dct_internal`, which
  # already supports an arbitrary positive `n` (truncate / zero-pad on
  # the last axis); the docstring previously claimed `n` had to be
  # `None`. See https://github.com/tensorflow/tensorflow/issues/102418.
  _validate_dct_arguments(input, type, n, axis, norm)
  inverse_type = {1: 1, 2: 3, 3: 2, 4: 4}[type]
  return _dct_internal(
      input, type=inverse_type, n=n, axis=axis, norm=norm, name=name)
