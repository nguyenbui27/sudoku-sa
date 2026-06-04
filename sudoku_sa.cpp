// Simulated Annealing for Generalized Sudoku
// Nguyen Bui, DePauw University, Spring 2026
//
// compile: g++ -std=c++17 -O2 -o sudoku_sa sudoku_sa.cpp
// run:     ./sudoku_sa
// then:    python3 plot_graphs.py

#include <algorithm>
#include <cmath>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

static std::mt19937 rng(42);

double rand01() {
    static std::uniform_real_distribution<double> dist(0.0, 1.0);
    return dist(rng);
}

int randInt(int lo, int hi) {  // returns value in [lo, hi)
    std::uniform_int_distribution<int> dist(lo, hi - 1);
    return dist(rng);
}

// store the board as a flat vector, row-major: board[i*m + j] is cell (i,j)
using Board = std::vector<int>;

inline int  cell(const Board& b, int m, int r, int c) { return b[r * m + c]; }
inline int& cell(Board& b,       int m, int r, int c) { return b[r * m + c]; }


// --- board generation ---

// builds a valid solved board using the cyclic shift construction
// board[i,j] = ( n*(i%n) + i/n + j ) % m + 1
Board cyclicBoard(int n) {
    int m = n * n;
    Board b(m * m);
    for (int i = 0; i < m; i++)
        for (int j = 0; j < m; j++)
            cell(b, m, i, j) = (n * (i % n) + i / n + j) % m + 1;
    return b;
}

// randomly shuffles a valid board while keeping it valid
// does: symbol permutation, row swaps within bands, col swaps within stacks,
//       band permutation, stack permutation
Board shuffleBoard(Board b, int n) {
    int m = n * n;

    // relabel all symbols
    std::vector<int> perm(m);
    std::iota(perm.begin(), perm.end(), 1);
    std::shuffle(perm.begin(), perm.end(), rng);
    for (auto& v : b) v = perm[v - 1];

    // shuffle rows inside each band of n rows
    for (int band = 0; band < n; band++) {
        std::vector<int> rows(n);
        std::iota(rows.begin(), rows.end(), band * n);
        std::shuffle(rows.begin(), rows.end(), rng);
        Board tmp = b;
        for (int i = 0; i < n; i++)
            for (int j = 0; j < m; j++)
                cell(tmp, m, band * n + i, j) = cell(b, m, rows[i], j);
        b = tmp;
    }

    // shuffle columns inside each stack of n columns
    for (int stack = 0; stack < n; stack++) {
        std::vector<int> cols(n);
        std::iota(cols.begin(), cols.end(), stack * n);
        std::shuffle(cols.begin(), cols.end(), rng);
        Board tmp = b;
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                cell(tmp, m, i, stack * n + j) = cell(b, m, i, cols[j]);
        b = tmp;
    }

    // shuffle the bands themselves
    {
        std::vector<int> bands(n);
        std::iota(bands.begin(), bands.end(), 0);
        std::shuffle(bands.begin(), bands.end(), rng);
        Board tmp = b;
        for (int i = 0; i < n; i++)
            for (int j = 0; j < m; j++)
                for (int r = 0; r < n; r++)
                    cell(tmp, m, i * n + r, j) = cell(b, m, bands[i] * n + r, j);
        b = tmp;
    }

    // shuffle the stacks themselves
    {
        std::vector<int> stacks(n);
        std::iota(stacks.begin(), stacks.end(), 0);
        std::shuffle(stacks.begin(), stacks.end(), rng);
        Board tmp = b;
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                for (int c = 0; c < n; c++)
                    cell(tmp, m, i, j * n + c) = cell(b, m, i, stacks[j] * n + c);
        b = tmp;
    }

    return b;
}

struct Puzzle {
    Board solved;
    std::vector<bool> fixed;  // true = clue cell, can't be moved
    int n, m;
};

Puzzle makePuzzle(int n, double clueFraction = 0.82) {
    int m = n * n;
    Puzzle p;
    p.n = n;
    p.m = m;
    p.solved = shuffleBoard(cyclicBoard(n), n);
    p.fixed.assign(m * m, false);

    int numClues = std::max((int)(clueFraction * m * m), m);
    std::vector<int> indices(m * m);
    std::iota(indices.begin(), indices.end(), 0);
    std::shuffle(indices.begin(), indices.end(), rng);
    for (int k = 0; k < numClues; k++)
        p.fixed[indices[k]] = true;

    return p;
}

// fills non-fixed cells so that every nxn subgrid is already a valid permutation
// this way we start with the subgrid constraint satisfied and only need to fix rows/cols
Board initBoard(const Puzzle& p) {
    int n = p.n, m = p.m;
    Board b = p.solved;

    for (int bi = 0; bi < n; bi++) {
        for (int bj = 0; bj < n; bj++) {
            std::vector<bool> present(m + 1, false);
            std::vector<std::pair<int,int>> freeCells;

            for (int r = bi*n; r < (bi+1)*n; r++)
                for (int c = bj*n; c < (bj+1)*n; c++)
                    if (p.fixed[r*m+c])
                        present[cell(b, m, r, c)] = true;
                    else
                        freeCells.push_back({r, c});

            std::vector<int> missing;
            for (int v = 1; v <= m; v++)
                if (!present[v]) missing.push_back(v);

            std::shuffle(missing.begin(), missing.end(), rng);
            for (int k = 0; k < (int)freeCells.size(); k++)
                cell(b, m, freeCells[k].first, freeCells[k].second) = missing[k];
        }
    }
    return b;
}


// --- energy function ---

// E(X) = sum over rows of (m - |distinct symbols in row|)
//       + sum over cols of (m - |distinct symbols in col|)
// E = 0 iff the board is a valid Sudoku solution
int energy(const Board& b, int m) {
    int E = 0;
    for (int i = 0; i < m; i++) {
        std::vector<bool> seen(m + 1, false);
        for (int j = 0; j < m; j++) {
            int v = cell(b, m, i, j);
            if (seen[v]) E++; else seen[v] = true;
        }
    }
    for (int j = 0; j < m; j++) {
        std::vector<bool> seen(m + 1, false);
        for (int i = 0; i < m; i++) {
            int v = cell(b, m, i, j);
            if (seen[v]) E++; else seen[v] = true;
        }
    }
    return E;
}

// computes E(Y) - E(X) for swapping cells (r1,c1) and (r2,c2)
// only the rows r1,r2 and cols c1,c2 can change, so we skip the full board scan
int deltaEnergy(const Board& b, int n, int m, int r1, int c1, int r2, int c2) {
    std::vector<int> rows, cols;
    rows.push_back(r1);
    if (r2 != r1) rows.push_back(r2);
    cols.push_back(c1);
    if (c2 != c1) cols.push_back(c2);

    auto rowViol = [&](int r) {
        std::vector<bool> seen(m + 1, false);
        int v = 0;
        for (int j = 0; j < m; j++) {
            int sym = cell(b, m, r, j);
            if (seen[sym]) v++; else seen[sym] = true;
        }
        return v;
    };
    auto colViol = [&](int c) {
        std::vector<bool> seen(m + 1, false);
        int v = 0;
        for (int i = 0; i < m; i++) {
            int sym = cell(b, m, i, c);
            if (seen[sym]) v++; else seen[sym] = true;
        }
        return v;
    };

    int oldE = 0;
    for (int r : rows) oldE += rowViol(r);
    for (int c : cols) oldE += colViol(c);

    // do the swap, measure, undo
    Board& bm = const_cast<Board&>(b);
    std::swap(cell(bm, m, r1, c1), cell(bm, m, r2, c2));

    int newE = 0;
    for (int r : rows) newE += rowViol(r);
    for (int c : cols) newE += colViol(c);

    std::swap(cell(bm, m, r1, c1), cell(bm, m, r2, c2));

    return newE - oldE;
}


// --- free cells per subgrid ---

// precompute which cells in each subgrid are not fixed clues
using FreeCells = std::vector<std::vector<std::pair<int,int>>>;

FreeCells buildFreeCells(const Puzzle& p) {
    int n = p.n, m = p.m;
    FreeCells fc(n * n);
    for (int bi = 0; bi < n; bi++)
        for (int bj = 0; bj < n; bj++) {
            int idx = bi * n + bj;
            for (int r = bi*n; r < (bi+1)*n; r++)
                for (int c = bj*n; c < (bj+1)*n; c++)
                    if (!p.fixed[r*m+c])
                        fc[idx].push_back({r, c});
        }
    return fc;
}


// --- proposal rules ---

struct Swap { int r1, c1, r2, c2; bool valid; };

// uniform: pick a subgrid at random, then pick two free cells in it at random
// symmetric proposal so standard Metropolis ratio is valid
Swap proposeUniform(const FreeCells& fc, int n) {
    std::vector<int> valid;
    for (int k = 0; k < n*n; k++)
        if ((int)fc[k].size() >= 2) valid.push_back(k);
    if (valid.empty()) return {0, 0, 0, 0, false};

    int idx = valid[randInt(0, (int)valid.size())];
    int a = randInt(0, (int)fc[idx].size());
    int b = randInt(0, (int)fc[idx].size() - 1);
    if (b >= a) b++;
    return {fc[idx][a].first, fc[idx][a].second,
            fc[idx][b].first, fc[idx][b].second, true};
}

int rowViolations(const Board& b, int m, int r) {
    std::vector<bool> seen(m + 1, false);
    int v = 0;
    for (int c = 0; c < m; c++) {
        int sym = cell(b, m, r, c);
        if (seen[sym]) v++; else seen[sym] = true;
    }
    return v;
}

int colViolations(const Board& b, int m, int c) {
    std::vector<bool> seen(m + 1, false);
    int v = 0;
    for (int r = 0; r < m; r++) {
        int sym = cell(b, m, r, c);
        if (seen[sym]) v++; else seen[sym] = true;
    }
    return v;
}

// weighted: choose conflicted subgrids and conflicted cells more often.
// note: this is not symmetric so strictly we need the full MH ratio,
// but I use the Metropolis ratio as an approximation and check performance.
Swap proposeWeighted(const Board& b, const FreeCells& fc, int n, int m) {
    std::vector<int> valid;
    std::vector<double> weights;

    for (int k = 0; k < n*n; k++) {
        if ((int)fc[k].size() < 2) continue;
        int bi = k / n, bj = k % n;
        double v = 0;
        for (int r = bi*n; r < (bi+1)*n; r++) v += rowViolations(b, m, r);
        for (int c = bj*n; c < (bj+1)*n; c++) v += colViolations(b, m, c);
        valid.push_back(k);
        weights.push_back(v + 1.0);  // +1 so zero-violation subgrids still get some weight
    }
    if (valid.empty()) return {0, 0, 0, 0, false};

    std::discrete_distribution<int> dist(weights.begin(), weights.end());
    int idx = valid[dist(rng)];

    std::vector<double> cellWeights;
    for (auto [r, c] : fc[idx])
        cellWeights.push_back(1.0 + rowViolations(b, m, r) + colViolations(b, m, c));

    std::discrete_distribution<int> cellDist(cellWeights.begin(), cellWeights.end());
    int a = cellDist(rng);
    int bb = cellDist(rng);
    int guard = 0;
    while (bb == a && guard++ < 20) bb = cellDist(rng);
    if (bb == a) {
        bb = randInt(0, (int)fc[idx].size() - 1);
        if (bb >= a) bb++;
    }
    return {fc[idx][a].first, fc[idx][a].second,
            fc[idx][bb].first, fc[idx][bb].second, true};
}


// --- cooling schedules ---

enum class Schedule { GEOMETRIC, LOGARITHMIC, RECIPROCAL };

double getTemp(Schedule s, double T0, double param, int k) {
    double T = T0;
    if (s == Schedule::GEOMETRIC)
        T = T0 * std::pow(param, k);
    else if (s == Schedule::LOGARITHMIC)
        T = T0 / std::log((double)k + M_E);  // T0 at k=0 since log(e)=1
    else if (s == Schedule::RECIPROCAL)
        T = T0 / (1.0 + param * k);
    return std::max(T, 1e-10);
}


// --- initial temperature heuristic ---

// T0 = -mean(dE+) / log(p0)
// run random trial moves, average the positive energy jumps,
// then pick T0 so that uphill acceptance rate starts at p0 ~ 80%
double estimateT0(const Board& board, const FreeCells& fc,
                  int n, int m, int numTrials = 400, double p0 = 0.80) {
    double sumPos = 0;
    int countPos = 0;
    Board tmp = board;
    for (int t = 0; t < numTrials; t++) {
        Swap sw = proposeUniform(fc, n);
        if (!sw.valid) continue;
        int d = deltaEnergy(tmp, n, m, sw.r1, sw.c1, sw.r2, sw.c2);
        if (d > 0) { sumPos += d; countPos++; }
    }
    if (countPos == 0) return 1.0;
    return -(sumPos / countPos) / std::log(p0);
}


// --- simulated annealing ---

struct SAResult {
    Board best;
    int bestE;
    int iterations;
};

SAResult runSA(Board board, const Puzzle& p,
               Schedule sched, double param, int maxIter,
               const std::string& proposal = "uniform",
               double T0 = -1.0) {
    int n = p.n, m = p.m;
    FreeCells fc = buildFreeCells(p);

    if (T0 < 0) T0 = estimateT0(board, fc, n, m);

    int Ecurr = energy(board, m);
    Board best = board;
    int Ebest = Ecurr;

    for (int k = 0; k < maxIter; k++) {
        double T = getTemp(sched, T0, param, k);

        Swap sw = (proposal == "weighted")
                  ? proposeWeighted(board, fc, n, m)
                  : proposeUniform(fc, n);
        if (!sw.valid) continue;

        int d = deltaEnergy(board, n, m, sw.r1, sw.c1, sw.r2, sw.c2);

        // accept if energy goes down, or with prob exp(-d/T) if it goes up
        if (d <= 0 || rand01() < std::exp(-(double)d / T)) {
            std::swap(cell(board, m, sw.r1, sw.c1), cell(board, m, sw.r2, sw.c2));
            Ecurr += d;
        }

        if (Ecurr < Ebest) { best = board; Ebest = Ecurr; }
        if (Ebest == 0) return {best, Ebest, k + 1};
    }
    return {best, Ebest, maxIter};
}


// --- greedy local search (baseline) ---

// same as SA but never accepts uphill moves
// this is the comparison that shows the value of uphill moves
SAResult runGreedy(Board board, const Puzzle& p, int maxIter) {
    int n = p.n, m = p.m;
    FreeCells fc = buildFreeCells(p);
    int Ecurr = energy(board, m);
    Board best = board;
    int Ebest = Ecurr;

    for (int k = 0; k < maxIter; k++) {
        Swap sw = proposeUniform(fc, n);
        if (!sw.valid) continue;
        int d = deltaEnergy(board, n, m, sw.r1, sw.c1, sw.r2, sw.c2);
        if (d <= 0) {
            std::swap(cell(board, m, sw.r1, sw.c1), cell(board, m, sw.r2, sw.c2));
            Ecurr += d;
        }
        if (Ecurr < Ebest) { best = board; Ebest = Ecurr; }
        if (Ebest == 0) return {best, Ebest, k + 1};
    }
    return {best, Ebest, maxIter};
}


// --- recovery strategies (what to do when SA terminates with E > 0) ---

struct RecoveryResult { int finalE; int attempts; int iterations; };

// one SA pass with a given starting temperature
SAResult saPass(Board board, const Puzzle& p,
                double T0, Schedule sched, double param, int maxIter,
                const std::string& proposal) {
    return runSA(board, p, sched, param, maxIter, proposal, T0);
}

// strategy 1: full restart
// throw away the current board and start from a new random initialization
// simple but wastes progress if the board was close to valid
RecoveryResult strategyRestart(const Puzzle& p, int maxAttempts, int maxIter,
                                Schedule sched = Schedule::GEOMETRIC,
                                double param = 0.9995,
                                const std::string& proposal = "uniform") {
    int n = p.n, m = p.m;
    int lastE = 0;
    int totalIter = 0;
    for (int a = 0; a < maxAttempts; a++) {
        Board board = initBoard(p);
        FreeCells fc = buildFreeCells(p);
        double T0 = estimateT0(board, fc, n, m);
        auto res = saPass(board, p, T0, sched, param, maxIter, proposal);
        lastE = res.bestE;
        totalIter += res.iterations;
        if (lastE == 0) return {0, a + 1, totalIter};
    }
    return {lastE, maxAttempts, totalIter};
}

// strategy 2: re-annealing
// keep the current board but reset T to a moderate value (25% of T0)
// more efficient than restart when the board only has a few violations left
RecoveryResult strategyReanneal(const Puzzle& p, int maxAttempts, int maxIter,
                                 Schedule sched = Schedule::GEOMETRIC,
                                 double param = 0.9995,
                                 double moderateFrac = 0.25,
                                 const std::string& proposal = "uniform") {
    int n = p.n, m = p.m;
    Board board = initBoard(p);
    FreeCells fc = buildFreeCells(p);
    double T0 = estimateT0(board, fc, n, m);
    int totalIter = 0;
    int lastE = energy(board, m);

    for (int a = 0; a < maxAttempts; a++) {
        double Tstart = (a == 0) ? T0 : T0 * moderateFrac;
        auto res = saPass(board, p, Tstart, sched, param, maxIter, proposal);
        board = res.best;
        lastE = res.bestE;
        totalIter += res.iterations;
        if (res.bestE == 0) return {0, a + 1, totalIter};
    }
    return {lastE, maxAttempts, totalIter};
}

// strategy 3: hybrid
// re-anneal a few times, then do a full restart if still stuck
RecoveryResult strategyHybrid(const Puzzle& p, int maxRestarts, int reannealPerRestart,
                               int maxIter,
                               Schedule sched = Schedule::GEOMETRIC,
                               double param = 0.9995,
                               double moderateFrac = 0.25,
                               const std::string& proposal = "uniform") {
    int n = p.n, m = p.m;
    int iterPerRun = maxIter; // full hybrid pass budget       
    int totalAttempts = 0;
    int totalIter = 0;
    int lastE = 0;

    for (int r = 0; r < maxRestarts; r++) {
        Board board = initBoard(p);
        FreeCells fc = buildFreeCells(p);
        double T0 = estimateT0(board, fc, n, m);

        for (int ra = 0; ra < reannealPerRestart; ra++) {
            totalAttempts++;
            double Tstart = (ra == 0) ? T0 : T0 * moderateFrac;
            auto res = saPass(board, p, Tstart, sched, param, iterPerRun, proposal);
            board = res.best;
            lastE = res.bestE;
            totalIter += res.iterations;
            if (lastE == 0) return {0, totalAttempts, totalIter};
        }
    }
    return {lastE, totalAttempts, totalIter};
}


// --- experiments ---

// graph 2: compare greedy, SA uniform, SA weighted on the same puzzle
void runGraph2(int n, int numTrials, int maxIter, const std::string& outFile) {
    std::cout << n*n << "x" << n*n
              << " board ";

    std::vector<int> gE, uE, wE;
    Puzzle p = makePuzzle(n);

    for (int t = 0; t < numTrials; t++) {
        std::cout << "  trial " << t+1 << "/" << numTrials << "...\r";
        std::cout.flush();

        Board b = initBoard(p);
        gE.push_back(runGreedy(b, p, maxIter).bestE);

        b = initBoard(p);
        uE.push_back(runSA(b, p, Schedule::GEOMETRIC, 0.9995, maxIter, "uniform").bestE);

        b = initBoard(p);
        wE.push_back(runSA(b, p, Schedule::GEOMETRIC, 0.9995, maxIter, "weighted").bestE);
    }
    std::cout << "\n";

    std::ofstream f(outFile);
    f << "trial,greedy,sa_uniform,sa_weighted\n";
    for (int t = 0; t < numTrials; t++)
        f << t << "," << gE[t] << "," << uE[t] << "," << wE[t] << "\n";

    std::cout << "  saved -> " << outFile << "\n\n";
}

// graph 5: compare the three recovery strategies
void runGraph5(int n, int numTrials, int maxIter, int maxAttempts,
               const std::string& outFile) {
    std::cout << n*n << "x" << n*n
              << " board ";

    std::vector<int> reE, raE, hyE;
    std::vector<int> reA, raA, hyA;

    for (int t = 0; t < numTrials; t++) {
        std::cout << "  trial " << t+1 << "/" << numTrials << "...\r";
        std::cout.flush();

        Puzzle p = makePuzzle(n);

        auto r1 = strategyRestart(p, maxAttempts, maxIter);
        auto r2 = strategyReanneal(p, maxAttempts, maxIter);
        auto r3 = strategyHybrid(p, maxAttempts, 3, maxIter);

        reE.push_back(r1.finalE); reA.push_back(r1.attempts);
        raE.push_back(r2.finalE); raA.push_back(r2.attempts);
        hyE.push_back(r3.finalE); hyA.push_back(r3.attempts);
    }
    std::cout << "\n";

    std::ofstream f(outFile);
    f << "trial,restart_E,restart_A,reanneal_E,reanneal_A,hybrid_E,hybrid_A\n";
    for (int t = 0; t < numTrials; t++)
        f << t << ","
          << reE[t] << "," << reA[t] << ","
          << raE[t] << "," << raA[t] << ","
          << hyE[t] << "," << hyA[t] << "\n";

    std::cout << "  saved -> " << outFile << "\n\n";
}

std::string scheduleName(Schedule s) {
    if (s == Schedule::GEOMETRIC) return "geometric";
    if (s == Schedule::LOGARITHMIC) return "logarithmic";
    return "reciprocal";
}

std::string csvQuote(const std::string& s) {
    std::string out = "\"";
    for (char ch : s) out += (ch == '"') ? "\"\"" : std::string(1, ch);
    out += "\"";
    return out;
}

struct ExperimentRow {
    int trial;
    int size;
    int n;
    std::string proposal;
    std::string recovery;
    int maxIter;
    int maxAttempts;
    int finalE;
    int solved;
    int attempts;
    int iterations;
    double seconds;
};

void writeRows(const std::vector<ExperimentRow>& rows, const std::string& outFile) {
    std::ofstream f(outFile);
    f << "trial,size,n,proposal,recovery,max_iter,max_attempts,final_energy,solved,"
         "attempts,iterations,seconds\n";
    f << std::fixed << std::setprecision(6);
    for (const auto& r : rows) {
        f << r.trial << "," << r.size << "," << r.n << ","
          << r.proposal << "," << r.recovery << ","
          << r.maxIter << "," << r.maxAttempts << ","
          << r.finalE << "," << r.solved << ","
          << r.attempts << "," << r.iterations << ","
          << r.seconds << "\n";
    }
}

ExperimentRow runOneExperiment(int trial, int n, const std::string& proposal,
                               const std::string& recovery, int maxIter,
                               int maxAttempts, double alpha = 0.9995) {
    Puzzle p = makePuzzle(n);
    auto start = std::chrono::steady_clock::now();

    int effectiveIter = maxIter;
    int effectiveAttempts = maxAttempts;
    if (proposal == "weighted") {
        effectiveIter = maxIter * 3;
        if (recovery == "reanneal") effectiveAttempts = maxAttempts * 3;
        if (recovery == "hybrid") effectiveAttempts = maxAttempts * 5;
    }

    int finalE = 0, attempts = 1, iterations = 0;
    if (recovery == "none") {
        Board b = initBoard(p);
        auto res = runSA(b, p, Schedule::GEOMETRIC, alpha, effectiveIter, proposal);
        finalE = res.bestE;
        iterations = res.iterations;
    } else if (recovery == "restart") {
        auto res = strategyRestart(p, effectiveAttempts, effectiveIter, Schedule::GEOMETRIC,
                                   alpha, proposal);
        finalE = res.finalE;
        attempts = res.attempts;
        iterations = res.iterations;
    } else if (recovery == "reanneal") {
        auto res = strategyReanneal(p, effectiveAttempts, effectiveIter, Schedule::GEOMETRIC,
                                    alpha, 0.25, proposal);
        finalE = res.finalE;
        attempts = res.attempts;
        iterations = res.iterations;
    } else {
        auto res = strategyHybrid(p, effectiveAttempts, 3, effectiveIter, Schedule::GEOMETRIC,
                                  alpha, 0.25, proposal);
        finalE = res.finalE;
        attempts = res.attempts;
        iterations = res.iterations;
    }

    auto end = std::chrono::steady_clock::now();
    double seconds = std::chrono::duration<double>(end - start).count();
    return {trial, n * n, n, proposal, recovery, maxIter, maxAttempts,
            finalE, finalE == 0 ? 1 : 0, attempts, iterations, seconds};
}

void runFinalComparison(int n, int numTrials, int maxIter, int maxAttempts,
                        const std::string& outFile) {
    std::vector<std::string> proposals = {"uniform", "weighted"};
    std::vector<std::string> recoveries = {"none", "restart", "reanneal", "hybrid"};
    std::vector<ExperimentRow> rows;

    std::cout << "final comparison on " << n*n << "x" << n*n
              << ", trials=" << numTrials << ", iter=" << maxIter << "\n";
    for (int t = 0; t < numTrials; t++) {
        for (const auto& proposal : proposals) {
            for (const auto& recovery : recoveries) {
                std::cout << "  trial " << t + 1 << "/" << numTrials
                          << " " << proposal << " " << recovery << "        \r";
                std::cout.flush();
                rows.push_back(runOneExperiment(t, n, proposal, recovery,
                                                 maxIter, maxAttempts));
            }
        }
    }
    std::cout << "\n";
    writeRows(rows, outFile);
    std::cout << "  saved -> " << outFile << "\n\n";
}

void runBudgetSweep(int n, int numTrials, int maxAttempts,
                    const std::vector<int>& budgets,
                    const std::string& outFile) {
    std::vector<ExperimentRow> rows;
    std::cout << "budget sweep on " << n*n << "x" << n*n << "\n";
    for (int maxIter : budgets) {
        for (int t = 0; t < numTrials; t++) {
            std::cout << "  iter=" << maxIter << " trial "
                      << t + 1 << "/" << numTrials << "        \r";
            std::cout.flush();
            rows.push_back(runOneExperiment(t, n, "weighted", "hybrid",
                                             maxIter, maxAttempts));
        }
    }
    std::cout << "\n";
    writeRows(rows, outFile);
    std::cout << "  saved -> " << outFile << "\n\n";
}

void runSizeSweep(int numTrials, int maxIter, int maxAttempts,
                  const std::string& outFile) {
    std::vector<ExperimentRow> rows;
    std::vector<int> ns = {3, 4, 5};
    std::cout << "size sweep\n";
    for (int n : ns) {
        for (int t = 0; t < numTrials; t++) {
            std::cout << "  size=" << n*n << " trial "
                      << t + 1 << "/" << numTrials << "        \r";
            std::cout.flush();
            rows.push_back(runOneExperiment(t, n, "weighted", "hybrid",
                                             maxIter, maxAttempts));
        }
    }
    std::cout << "\n";
    writeRows(rows, outFile);
    std::cout << "  saved -> " << outFile << "\n\n";
}

int argInt(int argc, char** argv, const std::string& key, int fallback) {
    for (int i = 1; i + 1 < argc; i++)
        if (argv[i] == key) return std::stoi(argv[i + 1]);
    return fallback;
}

std::string argStr(int argc, char** argv, const std::string& key,
                   const std::string& fallback) {
    for (int i = 1; i + 1 < argc; i++)
        if (argv[i] == key) return argv[i + 1];
    return fallback;
}

int main(int argc, char** argv) {
    std::cout << "SA Sudoku -- generating graph data\n\n";

    std::string mode = argStr(argc, argv, "--mode", "quick");
    int trials = argInt(argc, argv, "--trials", mode == "paper" ? 50 : 3);
    int trials25 = argInt(argc, argv, "--trials25", mode == "paper" ? 25 : 2);
    int sweepTrials = argInt(argc, argv, "--sweep-trials", mode == "paper" ? 25 : 2);
    int iter = argInt(argc, argv, "--iter", mode == "paper" ? 200000 :200000);
    int attempts = argInt(argc,argv, "--attempts",10); 

    if (mode == "paper") {
        runGraph2(4, trials, iter, "graph2_data.csv");
        runFinalComparison(4, trials, iter, attempts, "final_comparison_16.csv");
        runFinalComparison(5, trials25, iter, attempts, "final_comparison_25.csv");
        runBudgetSweep(4, sweepTrials, attempts,
                       {50000, 100000, 200000, 500000},
                       "budget_sweep_16.csv");
        runSizeSweep(sweepTrials, iter, attempts, "size_sweep.csv");
        std::cout << "Done. Run: python3 plot_graphs.py --paper\n";
    } else {
        // Fast smoke-test data. Use --mode paper for publication-quality trials.
        runGraph2(4, 3,200000, "graph2_data.csv");
        runGraph5(4, 5,200000,10, "graph5_data.csv");
        runFinalComparison(4, trials, iter, attempts, "final_comparison_16.csv");
        std::cout << "Done. Run: python3 plot_graphs.py --paper\n";
    }
    return 0;
}
