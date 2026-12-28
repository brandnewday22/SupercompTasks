#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <omp.h>

double pi = 3.1415926535;
int n_harm = 100; // 100 дополнительных гармоник по заданию

// Последовательное прямое преобразование Фурье
void direct_dft(double *x, double *amp, double *phase, int N) {
    for (int k = 0; k < N; k++) {
        double re = 0;
        double im = 0;
        for (int n = 0; n < N; n++) {
            double angle = 2 * pi * k * n / N;
            re += x[n] * cos(angle);
            im -= x[n] * sin(angle);
        }
        amp[k] = sqrt(re * re + im * im) / N;
        phase[k] = atan2(im, re);
    }
}

// Последовательное обратное преобразование Фурье
void inverse_dft(double *amp, double *phase, double *x_new, int N) {
    for (int n = 0; n < N; n++) {
        double sum = 0;
        for (int k = 0; k < N; k++) {
            double angle = 2 * pi * k * n / N;
            sum += amp[k] * cos(angle + phase[k]);
        }
        x_new[n] = sum;
    }
}

// Параллельное прямое преобразование Фурье
void direct_dft_par(double *x, double *amp, double *phase, int N) {
    #pragma omp parallel for
    for (int k = 0; k < N; k++) {
        double re = 0;
        double im = 0;
        for (int n = 0; n < N; n++) {
            double angle = 2 * pi * k * n / N;
            re += x[n] * cos(angle);
            im -= x[n] * sin(angle);
        }
        amp[k] = sqrt(re * re + im * im) / N;
        phase[k] = atan2(im, re);
    }
}

// Параллельное обратное преобразование Фурье
void inverse_dft_par(double *amp, double *phase, double *x_new, int N) {
    #pragma omp parallel for
    for (int n = 0; n < N; n++) {
        double sum = 0;
        for (int k = 0; k < N; k++) {
            double angle = 2 * pi * k * n / N;
            sum += amp[k] * cos(angle + phase[k]);
        }
        x_new[n] = sum;
    }
}

int main() {
    time_t current_time;
    time(&current_time);
    srand(current_time);

    // Массивы параметров для серии экспериментов (пункт h):
    int sizes[3] = {4096, 8192, 16384}; // разные объемы вычислений (длина выборки сигнала N)
    int threads[4] = {2, 4, 6, 24};     // разное количество параллельных нитей

    // Параметры нашей основной гармоники
    double A0 = 5.0;          // амплитуда
    double phi0 = pi / 4.0;   // начальная фаза (в радианах)
    int k0 = 3;               // дискретная частота (измеряется в количестве полных колебаний/периодов на длине выборки N)

    // Параметры 100 случайных гармоник
    double *rand_amp = (double*)malloc(n_harm * sizeof(double));
    double *rand_phase = (double*)malloc(n_harm * sizeof(double));
    int *rand_freq = (int*)malloc(n_harm * sizeof(int));

    // Задаем параметры гармоник исходного непрерывного сигнала (еще без привязки к дискретным точкам)
    for (int m = 0; m < n_harm; m++) {
        rand_amp[m] = 0.5 + (double)rand() / RAND_MAX * 3.5;       // амплитуда от 0.5 до 4.0
        rand_phase[m] = -pi + (double)rand() / RAND_MAX * 2 * pi;  // фаза от -pi до pi (в радианах)
        rand_freq[m] = 10 + rand() % 490;                          // частота от 10 до 500 (периодов на выборку N)
    }

    for (int s = 0; s < 3; s++) {
        int N = sizes[s];

        double *x = (double*)malloc(N * sizeof(double));
        double *amp = (double*)malloc(N * sizeof(double));
        double *phase = (double*)malloc(N * sizeof(double));
        double *x_new = (double*)malloc(N * sizeof(double));

        //Дискретизация сигнала: непрерывная сумма гармоник в дискретный массив из N точек
        for (int n = 0; n < N; n++) {
            x[n] = A0 * cos(2 * pi * k0 * n / N + phi0);
            for (int m = 0; m < n_harm; m++) {
                x[n] += rand_amp[m] * cos(2 * pi * rand_freq[m] * n / N + rand_phase[m]);
            }
        }

        //запуск последовательного алгоритма
        double start = omp_get_wtime();
        direct_dft(x, amp, phase, N);
        inverse_dft(amp, phase, x_new, N);
        double t_seq = omp_get_wtime() - start;

        //Проверяем точность восстановления сигнала
        double max_err = 0;
        for (int n = 0; n < N; n++) {
            double diff = fabs(x[n] - x_new[n]);
            if (diff > max_err) max_err = diff;
        }

        printf("N = %d | Последовательно: %.4f сек | Ошибка: %.10f\n", N, t_seq, max_err);
        printf("  Гармоника k0=3: A = %.3f (было %.3f), phi = %.3f (было %.3f)\n",
               amp[k0] * 2, A0, phase[k0], phi0);

        //запуск параллельного алгоритма на том же самом сигнале x
        for (int t = 0; t < 4; t++) {
            int num_t = threads[t];
            omp_set_num_threads(num_t);

            start = omp_get_wtime();
            direct_dft_par(x, amp, phase, N);
            inverse_dft_par(amp, phase, x_new, N);
            double t_par = omp_get_wtime() - start;

            printf("  Нитей: %2d | Время: %.4f сек | Ускорение: %.2fx\n",
                   num_t, t_par, t_seq / t_par);
        }
        printf("------------------------------------------------------------\n");

        free(x);
        free(amp);
        free(phase);
        free(x_new);
    }

    free(rand_amp);
    free(rand_phase);
    free(rand_freq);

    return 0;
}

