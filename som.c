#define _POSIX_C_SOURCE 200809L

/******************************************************************************

                      ===================
        Network:      Self-Organizing Map
                      ===================

        Application:  Control
                      Pole Balancing Problem

        Author:       Karsten Kutza
        Date:         6.6.96

        Modified by:  Emmanuel Lochin
                      - added function UseNet(); to play with the NN
                      - added signal handling
		              - added configuration options

        Reference:    T. Kohonen
                      Self-Organized Formation
                      of Topologically Correct Feature Maps
                      Biological Cybernetics, 43, pp. 59-69, 1982

                      The self-organizing map (SOM) is a competitive network
                      with the ability to form topology-preserving mappings
                      between its input and output spaces. In this program the
                      network learns to balance a pole by applying forces at
                      the base of the pole.
 ******************************************************************************/

#include <errno.h>
#include <getopt.h>
#include <limits.h>
#include <math.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef int INT;
typedef double REAL;

#define AND &&

#define PI   (2.0 * asin(1.0))
#define SQR(x) ((x) * (x))

/******************************************************************************
 * APPLICATION PARAMETERS
 ******************************************************************************/

#define ROWS        25
#define COLS        25

#define N           2
#define C           (ROWS * COLS)
#define M           1

#define TRAIN_STEPS 8000
#define BALANCED    100

/* Simulation parameters of the pole. */
#define L           1.0
#define MC          1.0
#define MP          1.0
#define G           9.81
#define T           0.1
#define STEPS       10

/******************************************************************************
 * DATA STRUCTURES
 ******************************************************************************/

typedef struct {
  INT Units;
  REAL *Output;
  REAL **Weight;
  REAL *StepSize;
  REAL *dScoreMean;
} LAYER;

typedef struct {
  LAYER *InputLayer;
  LAYER *KohonenLayer;
  LAYER *OutputLayer;
  INT Winner;
  REAL Alpha;
  REAL Alpha_;
  REAL Alpha__;
  REAL Gamma;
  REAL Sigma;
} NET;

typedef struct {
  REAL x;
  REAL xDot;
  REAL w;
  REAL wDot;
  REAL F;
} POLE;

typedef struct {
  uint64_t seed;
  INT train_steps;
  bool show_help;
  bool no_use_net;
  bool demo_only;
} AppConfig;

static volatile sig_atomic_t g_stop = 0;

static void PrintUsage(const char *prog)
{
  printf("Usage: %s [OPTIONS]\n", prog);
  printf("\n");
  printf("Options:\n");
  printf("  -h, --help           Show this help and exit\n");
  printf("  -s, --seed VALUE     Set RNG seed (default: 4715)\n");
  printf("  -n, --steps VALUE    Set training steps (default: %d)\n", TRAIN_STEPS);
  printf("      --no-use-net     Train, then exit without calling UseNet()\n");
  printf("      --demo-only      Skip training and run UseNet() immediately\n");
}

static bool ParseUnsigned64(const char *s, uint64_t *out)
{
  char *end = NULL;
  unsigned long long v;

  if (!s || !out) {
    return false;
  }
  errno = 0;
  v = strtoull(s, &end, 10);
  if (errno != 0 || end == s || *end != '\0') {
    return false;
  }
  *out = (uint64_t)v;
  return true;
}

static bool ParsePositiveInt(const char *s, INT *out)
{
  char *end = NULL;
  long v;

  if (!s || !out) {
    return false;
  }
  errno = 0;
  v = strtol(s, &end, 10);
  if (errno != 0 || end == s || *end != '\0') {
    return false;
  }
  if (v <= 0 || v > INT_MAX) {
    return false;
  }
  *out = (INT)v;
  return true;
}

static bool ParseArgs(int argc, char **argv, AppConfig *cfg)
{
  int opt;
  static const struct option long_opts[] = {
      {"help", no_argument, NULL, 'h'},
      {"seed", required_argument, NULL, 's'},
      {"steps", required_argument, NULL, 'n'},
      {"no-use-net", no_argument, NULL, 1000},
      {"demo-only", no_argument, NULL, 1001},
      {0, 0, 0, 0},
  };

  if (!cfg) {
    return false;
  }

  cfg->seed = 4715U;
  cfg->train_steps = TRAIN_STEPS;
  cfg->show_help = false;
  cfg->no_use_net = false;
  cfg->demo_only = false;

  while ((opt = getopt_long(argc, argv, "hs:n:", long_opts, NULL)) != -1) {
    switch (opt) {
      case 'h':
        cfg->show_help = true;
        break;
      case 's':
        if (!ParseUnsigned64(optarg, &cfg->seed)) {
          fprintf(stderr, "Invalid --seed value: %s\n", optarg);
          return false;
        }
        break;
      case 'n':
        if (!ParsePositiveInt(optarg, &cfg->train_steps)) {
          fprintf(stderr, "Invalid --steps value: %s\n", optarg);
          return false;
        }
        break;
      case 1000:
        cfg->no_use_net = true;
        break;
      case 1001:
        cfg->demo_only = true;
        break;
      default:
        return false;
    }
  }

  if (cfg->no_use_net && cfg->demo_only) {
    fprintf(stderr, "Options --no-use-net and --demo-only are mutually exclusive.\n");
    return false;
  }

  if (optind < argc) {
    fprintf(stderr, "Unexpected argument: %s\n", argv[optind]);
    return false;
  }

  return true;
}

/******************************************************************************
 * SIGNAL HANDLING
 ******************************************************************************/

static void handle_stop_signal(int sig)
{
  (void)sig;
  g_stop = 1;
}

static bool InstallSignalHandlers(void)
{
  struct sigaction sa;
  memset(&sa, 0, sizeof(sa));
  sa.sa_handler = handle_stop_signal;
  sigemptyset(&sa.sa_mask);

  if (sigaction(SIGINT, &sa, NULL) != 0) {
    return false;
  }
  if (sigaction(SIGTERM, &sa, NULL) != 0) {
    return false;
  }
  if (sigaction(SIGQUIT, &sa, NULL) != 0) {
    return false;
  }
  if (sigaction(SIGFPE, &sa, NULL) != 0) {
    return false;
  }
  return true;
}

static void SleepMilliseconds(long ms)
{
  struct timespec req;
  struct timespec rem;

  if (ms <= 0) {
    return;
  }
  req.tv_sec = ms / 1000;
  req.tv_nsec = (ms % 1000) * 1000000L;
  while (nanosleep(&req, &rem) != 0 && errno == EINTR) {
    req = rem;
  }
}

/******************************************************************************
 * RANDOMS DRAWN FROM DISTRIBUTIONS
 ******************************************************************************/

static void InitializeRandoms(uint64_t seed)
{
  srand((unsigned int)(seed & 0xFFFFFFFFu));
}

static REAL RandomEqualREAL(REAL low, REAL high)
{
  return ((REAL)rand() / (REAL)RAND_MAX) * (high - low) + low;
}

static REAL RandomNormalREAL(REAL mu, REAL sigma)
{
  REAL x;
  REAL fx;

  do {
    x = RandomEqualREAL(mu - 3.0 * sigma, mu + 3.0 * sigma);
    fx = (1.0 / (sqrt(2.0 * PI) * sigma)) * exp(-SQR(x - mu) / (2.0 * SQR(sigma)));
  } while (fx < RandomEqualREAL(0.0, 1.0));

  return x;
}

/******************************************************************************
 * POLE SIMULATION
 ******************************************************************************/

static void InitializePole(POLE *pole)
{
  do {
    pole->x = 0.0;
    pole->xDot = 0.0;
    pole->w = RandomEqualREAL(-30.0, 30.0);
    pole->wDot = 0.0;
    pole->F = 0.0;
  } while (pole->w == 0.0);
}

static void SimulatePole(POLE *pole)
{
  INT s;
  REAL x = pole->x;
  REAL xDot = pole->xDot;
  REAL w = (pole->w / 180.0) * PI;
  REAL wDot = (pole->wDot / 180.0) * PI;
  REAL F = pole->F;

  for (s = 0; s < STEPS; s++) {
    REAL wDotDot;
    REAL xDotDot;

    wDotDot = (G * sin(w) + cos(w) * ((-F - MP * L * SQR(wDot) * sin(w)) / (MC + MP))) /
              (L * ((REAL)4.0 / 3.0 - (MP * SQR(cos(w))) / (MC + MP)));

    xDotDot = (F + MP * L * (SQR(wDot) * sin(w) - wDotDot * cos(w))) / (MC + MP);

    x += (T / (REAL)STEPS) * xDot;
    xDot += (T / (REAL)STEPS) * xDotDot;
    w += (T / (REAL)STEPS) * wDot;
    wDot += (T / (REAL)STEPS) * wDotDot;
  }

  pole->x = x;
  pole->xDot = xDot;
  pole->w = (w / PI) * 180.0;
  pole->wDot = (wDot / PI) * 180.0;
}

static bool PoleStillBalanced(const POLE *pole)
{
  return (pole->w >= -60.0) AND (pole->w <= 60.0);
}

static REAL ScoreOfPole(const POLE *pole)
{
  return -SQR(pole->w);
}

/******************************************************************************
 * NETWORK ALLOCATION AND HELPERS
 ******************************************************************************/

static bool GenerateNetwork(NET *net)
{
  INT i;

  memset(net, 0, sizeof(*net));

  net->InputLayer = (LAYER *)calloc(1, sizeof(LAYER));
  net->KohonenLayer = (LAYER *)calloc(1, sizeof(LAYER));
  net->OutputLayer = (LAYER *)calloc(1, sizeof(LAYER));
  if (!net->InputLayer || !net->KohonenLayer || !net->OutputLayer) {
    return false;
  }

  net->InputLayer->Units = N;
  net->InputLayer->Output = (REAL *)calloc((size_t)N, sizeof(REAL));
  if (!net->InputLayer->Output) {
    return false;
  }

  net->KohonenLayer->Units = C;
  net->KohonenLayer->Output = (REAL *)calloc((size_t)C, sizeof(REAL));
  net->KohonenLayer->Weight = (REAL **)calloc((size_t)C, sizeof(REAL *));
  net->KohonenLayer->StepSize = (REAL *)calloc((size_t)C, sizeof(REAL));
  net->KohonenLayer->dScoreMean = (REAL *)calloc((size_t)C, sizeof(REAL));
  if (!net->KohonenLayer->Output || !net->KohonenLayer->Weight ||
      !net->KohonenLayer->StepSize || !net->KohonenLayer->dScoreMean) {
    return false;
  }

  net->OutputLayer->Units = M;
  net->OutputLayer->Output = (REAL *)calloc((size_t)M, sizeof(REAL));
  net->OutputLayer->Weight = (REAL **)calloc((size_t)M, sizeof(REAL *));
  if (!net->OutputLayer->Output || !net->OutputLayer->Weight) {
    return false;
  }

  for (i = 0; i < C; i++) {
    net->KohonenLayer->Weight[i] = (REAL *)calloc((size_t)N, sizeof(REAL));
    if (!net->KohonenLayer->Weight[i]) {
      return false;
    }
  }
  for (i = 0; i < M; i++) {
    net->OutputLayer->Weight[i] = (REAL *)calloc((size_t)C, sizeof(REAL));
    if (!net->OutputLayer->Weight[i]) {
      return false;
    }
  }

  return true;
}

static void DestroyNetwork(NET *net)
{
  INT i;

  if (!net) {
    return;
  }

  if (net->KohonenLayer && net->KohonenLayer->Weight) {
    for (i = 0; i < C; i++) {
      free(net->KohonenLayer->Weight[i]);
    }
  }
  if (net->OutputLayer && net->OutputLayer->Weight) {
    for (i = 0; i < M; i++) {
      free(net->OutputLayer->Weight[i]);
    }
  }

  if (net->InputLayer) {
    free(net->InputLayer->Output);
    free(net->InputLayer);
  }
  if (net->KohonenLayer) {
    free(net->KohonenLayer->Output);
    free(net->KohonenLayer->Weight);
    free(net->KohonenLayer->StepSize);
    free(net->KohonenLayer->dScoreMean);
    free(net->KohonenLayer);
  }
  if (net->OutputLayer) {
    free(net->OutputLayer->Output);
    free(net->OutputLayer->Weight);
    free(net->OutputLayer);
  }

  memset(net, 0, sizeof(*net));
}

static void RandomWeights(NET *net)
{
  INT i;
  INT j;

  for (i = 0; i < net->KohonenLayer->Units; i++) {
    for (j = 0; j < net->InputLayer->Units; j++) {
      net->KohonenLayer->Weight[i][j] = RandomEqualREAL(-30.0, 30.0);
    }
  }
  for (i = 0; i < net->OutputLayer->Units; i++) {
    for (j = 0; j < net->KohonenLayer->Units; j++) {
      net->OutputLayer->Weight[i][j] = 0.0;
    }
  }
}

static void SetInput(NET *net, const REAL *input)
{
  INT i;
  for (i = 0; i < net->InputLayer->Units; i++) {
    net->InputLayer->Output[i] = input[i];
  }
}

static void GetOutput(const NET *net, REAL *output)
{
  INT i;
  for (i = 0; i < net->OutputLayer->Units; i++) {
    output[i] = net->OutputLayer->Output[i];
  }
}

/******************************************************************************
 * PROPAGATION AND LEARNING
 ******************************************************************************/

static void PropagateToKohonen(NET *net)
{
  INT i;
  INT j;
  REAL minOut = HUGE_VAL;

  for (i = 0; i < net->KohonenLayer->Units; i++) {
    REAL sum = 0.0;
    for (j = 0; j < net->InputLayer->Units; j++) {
      REAL out = net->InputLayer->Output[j];
      REAL weight = net->KohonenLayer->Weight[i][j];
      sum += SQR(out - weight);
    }
    net->KohonenLayer->Output[i] = sqrt(sum);
    if (net->KohonenLayer->Output[i] < minOut) {
      minOut = net->KohonenLayer->Output[i];
      net->Winner = i;
    }
  }
}

static void PropagateToOutput(NET *net)
{
  INT i;
  for (i = 0; i < net->OutputLayer->Units; i++) {
    net->OutputLayer->Output[i] = net->OutputLayer->Weight[i][net->Winner];
  }
}

static void PropagateNet(NET *net)
{
  PropagateToKohonen(net);
  PropagateToOutput(net);
}

static REAL Neighborhood(const NET *net, INT i)
{
  INT iRow = i / COLS;
  INT iCol = i % COLS;
  INT jRow = net->Winner / COLS;
  INT jCol = net->Winner % COLS;
  REAL distance = sqrt(SQR((REAL)(iRow - jRow)) + SQR((REAL)(iCol - jCol)));

  return exp(-SQR(distance) / (2.0 * SQR(net->Sigma)));
}

static void TrainKohonen(NET *net, const REAL *input)
{
  INT i;
  INT j;

  for (i = 0; i < net->KohonenLayer->Units; i++) {
    REAL lambda = Neighborhood(net, i);
    for (j = 0; j < net->InputLayer->Units; j++) {
      REAL out = input[j];
      REAL weight = net->KohonenLayer->Weight[i][j];
      net->KohonenLayer->Weight[i][j] += net->Alpha * lambda * (out - weight);
    }
    net->KohonenLayer->StepSize[i] += net->Alpha__ * lambda * -net->KohonenLayer->StepSize[i];
  }
}

static void TrainOutput(NET *net, const REAL *output)
{
  INT i;
  INT j;

  for (i = 0; i < net->OutputLayer->Units; i++) {
    for (j = 0; j < net->KohonenLayer->Units; j++) {
      REAL out = output[i];
      REAL weight = net->OutputLayer->Weight[i][j];
      REAL lambda = Neighborhood(net, j);
      net->OutputLayer->Weight[i][j] += net->Alpha_ * lambda * (out - weight);
    }
  }
}

static void TrainUnits(NET *net, const REAL *input, const REAL *output)
{
  TrainKohonen(net, input);
  TrainOutput(net, output);
}

/******************************************************************************
 * APPLICATION-SPECIFIC LOGGING
 ******************************************************************************/

static bool InitializeApplication(const NET *net, FILE **log_fp)
{
  INT i;

  if (!log_fp) {
    return false;
  }
  *log_fp = fopen("SOM.txt", "w");
  if (!*log_fp) {
    return false;
  }
  for (i = 0; i < net->KohonenLayer->Units; i++) {
    ((NET *)net)->KohonenLayer->StepSize[i] = 1.0;
    ((NET *)net)->KohonenLayer->dScoreMean[i] = 0.0;
  }
  return true;
}

static void WriteNet(const NET *net, FILE *log_fp)
{
  INT r;
  INT c;

  if (!log_fp) {
    return;
  }

  fprintf(log_fp, "\n\n\n");
  for (r = 0; r < ROWS; r++) {
    for (c = 0; c < COLS; c++) {
      INT idx = r * COLS + c;
      REAL x = net->KohonenLayer->Weight[idx][0];
      REAL y = net->KohonenLayer->Weight[idx][1];
      REAL z = net->OutputLayer->Weight[0][idx];
      fprintf(log_fp, "([%5.1f deg, %5.1f deg], %5.1fN)    ", x, y, z);
    }
    fprintf(log_fp, "\n");
  }
}

static void FinalizeApplication(FILE *log_fp)
{
  if (log_fp) {
    fclose(log_fp);
  }
}

/******************************************************************************
 * TRAINING / EVALUATION
 ******************************************************************************/

static void TrainNet(NET *net, FILE *log_fp, INT train_steps)
{
  INT n = 0;
  REAL input[N];
  REAL output[M];
  REAL target[M];
  POLE pole;

  while (n < train_steps && !g_stop) {
    INT t = 0;
    REAL wOld;
    REAL wNew;
    REAL scoreOld;
    REAL scoreNew;

    InitializePole(&pole);
    if (log_fp) {
      fprintf(log_fp, " Time     Angle     Force\n");
      fprintf(log_fp, "%4.1fs    %5.1f deg    %5.1fN\n", t * T, pole.w, pole.F);
    }
    wOld = pole.w;
    scoreOld = ScoreOfPole(&pole);
    SimulatePole(&pole);
    wNew = pole.w;
    scoreNew = ScoreOfPole(&pole);

    while (n < train_steps && PoleStillBalanced(&pole) AND (t < BALANCED) && !g_stop) {
      REAL dScore;
      REAL dScoreMean;
      REAL stepSize;

      n++;
      t++;
      net->Alpha = 0.5 * pow(0.01, (REAL)n / (REAL)train_steps);
      net->Alpha_ = 0.5 * pow(0.01, (REAL)n / (REAL)train_steps);
      net->Alpha__ = 0.005;
      net->Gamma = 0.05;
      net->Sigma = 6.0 * pow(0.2, (REAL)n / (REAL)train_steps);

      input[0] = wOld;
      input[1] = wNew;
      SetInput(net, input);
      PropagateNet(net);
      GetOutput(net, output);

      pole.F = output[0];
      stepSize = net->KohonenLayer->StepSize[net->Winner];
      pole.F += stepSize * RandomNormalREAL(0.0, 10.0);

      if (log_fp) {
        fprintf(log_fp, "%4.1fs    %5.1f deg    %5.1fN\n", t * T, pole.w, pole.F);
      }

      wOld = pole.w;
      scoreOld = ScoreOfPole(&pole);
      SimulatePole(&pole);
      wNew = pole.w;
      scoreNew = ScoreOfPole(&pole);

      dScore = scoreNew - scoreOld;
      dScoreMean = net->KohonenLayer->dScoreMean[net->Winner];
      if (dScore > dScoreMean) {
        target[0] = pole.F;
        TrainUnits(net, input, target);
      }
      net->KohonenLayer->dScoreMean[net->Winner] += net->Gamma * (dScore - dScoreMean);
    }

    if (g_stop) {
      break;
    }

    if (PoleStillBalanced(&pole)) {
      if (log_fp) {
        fprintf(log_fp, "Pole still balanced after %0.1fs ...\n\n", t * T);
      }
      printf("Pole still balanced after %0.1fs ...\n", t * T);
      SleepMilliseconds(100);
    } else {
      if (log_fp) {
        fprintf(log_fp, "Pole fallen after %0.1fs ...\n\n", (t + 1) * T);
      }
      printf("%d Pole fallen after %0.1fs ...\n", n, (t + 1) * T);
      SleepMilliseconds(1);
    }
  }
}

static void UseNet(NET *net)
{
  REAL input[N];
  REAL output[M];
  POLE pole;

  InitializePole(&pole);
  while (PoleStillBalanced(&pole) && !g_stop) {
    input[0] = pole.w;
    SimulatePole(&pole);
    input[1] = pole.w;
    SetInput(net, input);
    PropagateNet(net);
    GetOutput(net, output);
    pole.F = output[0];
    printf("%5.1f deg %5.1f N\n", pole.w, pole.F);
  }
}

/******************************************************************************
 * MAIN
 ******************************************************************************/

int main(int argc, char **argv)
{
  AppConfig cfg;
  NET net;
  FILE *log_fp = NULL;
  int exit_code = EXIT_SUCCESS;

  if (!ParseArgs(argc, argv, &cfg)) {
    PrintUsage(argv[0]);
    return EXIT_FAILURE;
  }
  if (cfg.show_help) {
    PrintUsage(argv[0]);
    return EXIT_SUCCESS;
  }

  InitializeRandoms(cfg.seed);
  if (!InstallSignalHandlers()) {
    fprintf(stderr, "Failed to install signal handlers.\n");
    return EXIT_FAILURE;
  }

  if (!GenerateNetwork(&net)) {
    fprintf(stderr, "Failed to allocate network memory.\n");
    DestroyNetwork(&net);
    return EXIT_FAILURE;
  }

  RandomWeights(&net);
  if (!InitializeApplication(&net, &log_fp)) {
    fprintf(stderr, "Failed to open SOM.txt for writing.\n");
    exit_code = EXIT_FAILURE;
    goto cleanup;
  }

  if (cfg.demo_only) {
    printf("Demo-only mode: skipping training.\n");
  } else {
    TrainNet(&net, log_fp, cfg.train_steps);
    if (g_stop) {
      printf("Interrupted by signal.\n");
    } else {
      printf("Train finished.\n");
    }
  }

  WriteNet(&net, log_fp);
  FinalizeApplication(log_fp);
  log_fp = NULL;

  if (!g_stop && !cfg.no_use_net) {
    UseNet(&net);
  }

cleanup:
  FinalizeApplication(log_fp);
  DestroyNetwork(&net);
  return exit_code;
}
