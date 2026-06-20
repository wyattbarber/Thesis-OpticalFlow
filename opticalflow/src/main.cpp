#include <stdio.h>
#include "pico/stdlib.h"
#include "hardware/uart.h"
#include "Eigen/Dense"

const int LED_PIN = 25;
bool led_state;

using namespace Eigen;

template<typename Derived1, typename Derived2>
auto convolve( MatrixBase<Derived1>& image, MatrixBase<Derived2>& filter)
{
    using T = typename MatrixBase<Derived1>::Scalar;
    size_t N = image.rows();
    size_t M = image.cols();
    size_t K = filter.rows();

    Matrix<T, Dynamic, Dynamic> reshaped = Matrix<T, Dynamic, Dynamic>::Zero(N*M, K);
    for(size_t i = 0; i < (N-K)*(M-K); i++)
    {
        RowVector<T, Dynamic> row = image.block(i / M, i % M, K, K).reshaped(1, K*K);
        reshaped.row(i) = row;
    }

    return (reshaped * filter.reshaped(K*K,1)).reshaped(N-K, M-K);
}   

int main() {
    stdio_init_all();
    led_state = true;    
    gpio_init(LED_PIN);
    gpio_set_dir(LED_PIN, GPIO_OUT);

    while(true)
    {
        gpio_put(LED_PIN, led_state);
        led_state = !led_state;

        auto mat1 = MatrixXi::Ones(100, 100);
        Matrix<int, 3, 3> mat2 {
            {0, 1, 0}, 
            {-1, 3, 1}, 
            {0, 0, 1}
        };
        MatrixXi y = convolve(mat1, mat2);

        printf("%d\n", y.maxCoeff());
    }

    return 0;
}