#pragma once
#include <array>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <system_error>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace prism_studio {
// One synchronous caller per Vulkan runner. A job owns disjoint channel
// ranges, and all workers retire before flush, dispatch or buffer reuse.
class FlashCopy {
    static constexpr size_t lanes = 4;
    // Reuse makes four lanes worthwhile for the 3.07 MiB A2 local tensors.
    size_t threshold() const { return (team ? 2u : 4u) * 1024u * 1024u; }
    using Sources = std::vector<const uint16_t*>;

    class Team {
        std::array<std::thread, lanes - 1> workers;
        std::mutex mu;
        std::condition_variable start, done;
        size_t generation = 0, pending = 0;
        bool stopping = false;
        const void* job = nullptr;
        void (*invoke)(const void*, size_t) = nullptr;

        void work(size_t id) {
            size_t seen = 0;
            std::unique_lock<std::mutex> lock(mu);
            for (;;) {
                start.wait(lock, [&] { return stopping || generation != seen; });
                if (stopping) return;
                seen = generation;
                lock.unlock();
                invoke(job, id);
                lock.lock();
                if (--pending == 0) done.notify_one();
            }
        }
        void stop() {
            {
                std::lock_guard<std::mutex> lock(mu);
                stopping = true;
            }
            start.notify_all();
            for (auto& w : workers) if (w.joinable()) w.join();
        }

    public:
        Team() {
            try {
                for (size_t i = 0; i < workers.size(); ++i)
                    workers[i] = std::thread([this, i] { work(i + 1); });
            } catch (...) {
                stop();
                throw;
            }
        }
        ~Team() { stop(); }
        template <typename F>
        void run(const F& f) {
            {
                std::lock_guard<std::mutex> lock(mu);
                job = &f;
                invoke = [](const void* p, size_t i) { (*static_cast<const F*>(p))(i); };
                pending = workers.size();
                ++generation;
            }
            start.notify_all();
            f(0);
            std::unique_lock<std::mutex> lock(mu);
            done.wait(lock, [&] { return pending == 0; });
            job = nullptr;
        }
    };
    std::unique_ptr<Team> team;

    template <typename F>
    void copy(size_t c, bool parallel, const F& f) {
        if (!parallel) return f(0, c);
        auto lane = [&](size_t i) noexcept { f(c * i / lanes, c * (i + 1) / lanes); };
        if (team) return team->run(lane);
        std::array<std::thread, lanes - 1> workers;
        size_t started = 0;
        try {
            for (; started < workers.size(); ++started)
                workers[started] = std::thread(lane, started + 1);
        } catch (const std::system_error&) {
            for (size_t i = started + 1; i < lanes; ++i) lane(i);
        }
        lane(0);
        for (auto& w : workers) if (w.joinable()) w.join();
    }

    static void gather(size_t first, size_t last, size_t length, const Sources& src, uint16_t* dst) {
        if (src.size() == 1) {
            std::memcpy(dst + first * length, src[0] + first * length, (last - first) * length * 2);
            return;
        }
        for (size_t c = first; c < last; ++c)
            for (size_t i = 0; i < src.size(); ++i)
                std::memcpy(dst + (c * src.size() + i) * length, src[i] + c * length, length * 2);
    }

public:
    void reuse(bool enable) {
        if (!enable) {
            team.reset();
        } else if (!team) {
            try {
                team = std::make_unique<Team>();
            } catch (const std::system_error&) {
                // Under thread pressure use the short-lived copy path.
            }
        }
    }
    void upload(size_t c, size_t lq, size_t lk, const Sources& q, const Sources& k, const Sources& v,
                uint16_t* dq, uint16_t* dk, uint16_t* dv, bool skip_kv, bool rect) {
        const bool parallel_q = q.size() > 1 || c * lq * 2 >= threshold();
        const bool parallel_kv = k.size() > 1 || c * lk * 2 >= threshold();
        auto kv = [&](size_t first, size_t last) {
            gather(first, last, lk, k, dk);
            gather(first, last, lk, v, dv);
        };
        // The rectangular A1 path has a long Q and two shorter K/V matrices.
        // Submit one combined job when a resident team is available.
        const bool combine = !rect || team;
        copy(c, parallel_q || (combine && !skip_kv && parallel_kv), [&](size_t first, size_t last) {
            gather(first, last, lq, q, dq);
            if (!skip_kv && combine) kv(first, last);
        });
        if (!skip_kv && !combine) copy(c, parallel_kv, kv);
    }
    void download(size_t c, size_t l, const uint16_t* src, const std::vector<uint16_t*>& out) {
        copy(c, out.size() > 1 || c * l * 2 >= threshold(), [&](size_t first, size_t last) {
            if (out.size() == 1) {
                std::memcpy(out[0] + first * l, src + first * l, (last - first) * l * 2);
                return;
            }
            for (size_t j = first; j < last; ++j)
                for (size_t i = 0; i < out.size(); ++i)
                    std::memcpy(out[i] + j * l, src + (j * out.size() + i) * l, l * 2);
        });
    }
};
} // namespace prism_studio
