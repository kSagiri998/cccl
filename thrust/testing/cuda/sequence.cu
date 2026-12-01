#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/sequence.h>

#if _CCCL_HAS_NVFP16()
#  include <cuda_fp16.h>
#endif // _CCCL_HAS_NVFP16()

#include <unittest/unittest.h>

#ifdef THRUST_TEST_DEVICE_SIDE
template <typename ExecutionPolicy, typename Iterator>
__global__ void sequence_kernel(ExecutionPolicy exec, Iterator first, Iterator last)
{
  thrust::sequence(exec, first, last);
}

template <typename ExecutionPolicy, typename Iterator, typename T>
__global__ void sequence_kernel(ExecutionPolicy exec, Iterator first, Iterator last, T init)
{
  thrust::sequence(exec, first, last, init);
}

template <typename ExecutionPolicy, typename Iterator, typename T>
__global__ void sequence_kernel(ExecutionPolicy exec, Iterator first, Iterator last, T init, T step)
{
  thrust::sequence(exec, first, last, init, step);
}

template <typename ExecutionPolicy>
void TestSequenceDevice(ExecutionPolicy exec)
{
  thrust::device_vector<int> v(5);

  sequence_kernel<<<1, 1>>>(exec, v.begin(), v.end());
  {
    cudaError_t const err = cudaDeviceSynchronize();
    ASSERT_EQUAL(cudaSuccess, err);
  }

  thrust::device_vector<int> ref{0, 1, 2, 3, 4};
  ASSERT_EQUAL(v, ref);

  sequence_kernel<<<1, 1>>>(exec, v.begin(), v.end(), 10);
  {
    cudaError_t const err = cudaDeviceSynchronize();
    ASSERT_EQUAL(cudaSuccess, err);
  }

  ref = {10, 11, 12, 13, 14};
  ASSERT_EQUAL(v, ref);

  sequence_kernel<<<1, 1>>>(exec, v.begin(), v.end(), 10, 2);
  {
    cudaError_t const err = cudaDeviceSynchronize();
    ASSERT_EQUAL(cudaSuccess, err);
  }

  ref = {10, 12, 14, 16, 18};
  ASSERT_EQUAL(v, ref);
}

void TestSequenceDeviceSeq()
{
  TestSequenceDevice(thrust::seq);
}
DECLARE_UNITTEST(TestSequenceDeviceSeq);

void TestSequenceDeviceDevice()
{
  TestSequenceDevice(thrust::device);
}
DECLARE_UNITTEST(TestSequenceDeviceDevice);
#endif

void TestSequenceCudaStreams()
{
  using Vector = thrust::device_vector<int>;

  Vector v(5);

  cudaStream_t s;
  cudaStreamCreate(&s);

  thrust::sequence(thrust::cuda::par.on(s), v.begin(), v.end());
  cudaStreamSynchronize(s);

  Vector ref{0, 1, 2, 3, 4};
  ASSERT_EQUAL(v, ref);

  thrust::sequence(thrust::cuda::par.on(s), v.begin(), v.end(), 10);
  cudaStreamSynchronize(s);

  ref = {10, 11, 12, 13, 14};
  ASSERT_EQUAL(v, ref);

  thrust::sequence(thrust::cuda::par.on(s), v.begin(), v.end(), 10, 2);
  cudaStreamSynchronize(s);

  ref = {10, 12, 14, 16, 18};
  ASSERT_EQUAL(v, ref);

  cudaStreamDestroy(s);
}
DECLARE_UNITTEST(TestSequenceCudaStreams);

#if _CCCL_HAS_NVFP16()
void TestSequenceHalfIntegerIndex()
{
  thrust::device_vector<__half> output(65521);
  const auto one = __float2half_rn(1.0f);

  // A zero step still produces the initial value when the index overflows half.
  thrust::sequence(output.begin(), output.end(), one, __float2half_rn(0.0f));
  ASSERT_EQUAL(__half2float(output.back()), 1.0f);

  thrust::sequence(output.begin(), output.end(), one, __float2half_rn(0.5f));
  ASSERT_EQUAL(__half2float(output.back()), 32768.0f);

  // The float FMA rounds 2049 + 2^-24 to 2049, which rounds to the even half value 2048.
  thrust::sequence(output.begin(), output.begin() + 2050, __float2half_rn(0x1p-24f), one);
  ASSERT_EQUAL(__half2float(output[2049]), 2048.0f);

  thrust::sequence(output.begin(), output.begin() + 3, __float2half_rn(-65504.0f), __float2half_rn(65504.0f));
  ASSERT_EQUAL(__half2float(output[2]), 65504.0f);
}
DECLARE_UNITTEST(TestSequenceHalfIntegerIndex);
#endif // _CCCL_HAS_NVFP16()
