// Same elder-rule union-find as the repository's Python _superlevel_pairs.
// Only the discrete pairing is accelerated; PyTorch retains the original gradients.
#include <algorithm>
#include <numeric>
#include <vector>

extern "C" int superlevel_pairs(const double* values, int height, int width,
                                int periodic, int* births, int* deaths,
                                int* essential) {
    try {
        const int size = height * width;
        if (height < 1 || width < 1) return -1;
        std::vector<int> order(size), parent(size), birth(size);
        std::vector<unsigned char> active(size, 0);
        std::iota(order.begin(), order.end(), 0);
        std::iota(parent.begin(), parent.end(), 0);
        std::iota(birth.begin(), birth.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return values[a] != values[b] ? values[a] > values[b] : a < b;
        });
        auto find = [&](int node) {
            while (parent[node] != node) {
                parent[node] = parent[parent[node]];
                node = parent[node];
            }
            return node;
        };
        int count = 0;
        const int dr[4] = {-1, 1, 0, 0};
        const int dc[4] = {0, 0, -1, 1};
        for (int node : order) {
            active[node] = 1;
            std::vector<int> roots;
            for (int i = 0; i < 4; ++i) {
                int row = node / width + dr[i], col = node % width + dc[i];
                if (periodic) {
                    row = (row + height) % height;
                    col = (col + width) % width;
                } else if (row < 0 || row >= height || col < 0 || col >= width) {
                    continue;
                }
                int other = row * width + col;
                if (active[other]) roots.push_back(find(other));
            }
            std::sort(roots.begin(), roots.end());
            roots.erase(std::unique(roots.begin(), roots.end()), roots.end());
            if (roots.empty()) {
                parent[node] = node;
                birth[node] = node;
                continue;
            }
            int elder = node;
            for (int root : roots) {
                if (values[birth[root]] > values[birth[elder]] ||
                    (values[birth[root]] == values[birth[elder]] && birth[root] < birth[elder])) {
                    elder = root;
                }
            }
            parent[node] = elder;
            for (int root : roots) {
                root = find(root);
                if (root == elder) continue;
                births[count] = birth[root];
                deaths[count++] = node;
                parent[root] = elder;
            }
            parent[elder] = elder;
        }
        *essential = birth[find(order.back())];
        return count;
    } catch (...) {
        return -1;
    }
}
