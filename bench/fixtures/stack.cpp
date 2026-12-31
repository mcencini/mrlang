extern "C" float sample(float x, unsigned index) {
    volatile float row[64];
    row[index % 64] = x;
    return row[index % 64];
}
