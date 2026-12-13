#include <stdio.h>
#include <omp.h>

/* Увеличили число шагов с 1 000 000 до 100 000 000, так как 1 млн шагов 
   выполняется за ~1-2 мс, и накладные расходы на создание потоков 
   сильно искажают замер реального ускорения */
static long num_steps = 100000000;
double step;

int main()
{
    int i;
    double x, pi, sum = 0.0;
    double start_time, run_time_seq, run_time_par, speedup;

    step = 1.0 / (double)num_steps;

    // Последовательное выполнение
    start_time = omp_get_wtime(); //время начала последовательного расчета

    for (i = 1; i <= num_steps; i++) {
        x = (i - 0.5) * step;
        sum = sum + 4.0 / (1.0 + x * x);
    }
    pi = step * sum;

    run_time_seq = omp_get_wtime() - start_time; //итоговое время последовательного расчета
    printf("Последовательный алгос число пи = %f и время работы: %f секунд\n", pi, run_time_seq);


    // Параллельное выполнение с OpenMP
    sum = 0.0;

    start_time = omp_get_wtime(); //время начала параллельного расчета

    /*просто распараллеливаем цикл
    в каждой нити локальная копия координаты по х
    каждая линия считает свою площадь трапеции(кусочек интеграла)
    после завершения всех нитей reduction просуммирует площади трапеций 
    и сумму вернет в переменную sum
    */
    #pragma omp parallel for private(x) reduction(+:sum) 
    for (i = 1; i <= num_steps; i++) {
        x = (i - 0.5) * step;
        sum = sum + 4.0 / (1.0 + x * x);
    }
    pi = step * sum;

    run_time_par = omp_get_wtime() - start_time; //итоговое время параллельного расчета

    printf("Параллельный алгос с %d нитями число пи = %f и время работы: %f секунд\n",
           omp_get_max_threads(), pi, run_time_par);

    //Оценка ускорения
    speedup = run_time_seq / run_time_par;
    printf("Speedup: %.2fx\n", speedup);

    return 0;
}
