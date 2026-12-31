#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace loopgs::igs {

// The prefix solver can omit or reorder cameras. File names, unlike local
// descriptor slots, identify the same raw frame across successive solutions.
class VisitBudget {
    std::vector<std::string> names;
    std::array<int,40> id{}, count{};
    std::mt19937 tie{6517};
    int size=0, credit=0, highCredit=0;
    std::array<int,40> skipped{};
    std::array<bool,40> yielded{};

    uint32_t least(uint32_t exclude) {
        int best=0, tied=0;
        std::array<int,40> candidates;
        for(int i=0;i<size;++i) {
            if(uint32_t(i)==exclude)continue;
            int c=count[id[i]];
            if(!tied || c<best) { best=c; tied=0; }
            if(c==best)candidates[tied++]=i;
        }
        return uint32_t(candidates[tie()%tied]);
    }

public:
    bool bind(const std::vector<std::string>& paths,int n) {
        if(n<2 || n>40 || int(paths.size())!=n)return false;
        std::array<bool,40> taken{};
        for(int i=0;i<n;++i) {
            auto name=paths[i].substr(paths[i].find_last_of('/')+1);
            if(name.empty())return false;
            auto at=std::find(names.begin(),names.end(),name);
            int k=int(at-names.begin());
            if(k>=40 || taken[k])return false;
            if(at==names.end())names.push_back(name);
            id[i]=k;
            taken[k]=true;
        }
        size=n;
        return true;
    }

    // Spend a fraction of the existing 2 slots per step on under-visited
    // cameras. Counts include both slots already scheduled in this segment.
    void assign(uint32_t& a,uint32_t& b,int percent) {
        credit+=2*percent;
        if(credit>=200) { a=least(40); credit-=100; }
        if(credit>=100) { b=least(a); credit-=100; }
        ++count[id[a]];
        ++count[id[b]];
    }

    // At 168² keep the less visited member of the planned pair. A donor
    // must keep its next scheduled visit even after a camera reindex.
    void assignMid(uint32_t& a,uint32_t& b) {
        const bool first=visits(a)>visits(b);
        uint32_t& donor=first?a:b;
        const uint32_t other=first?b:a;
        yielded[id[other]]=false;
        auto& blocked=yielded[id[donor]];
        if(blocked)blocked=false;
        else {
            const auto receiver=least(other);
            if(visits(donor)-visits(receiver)>=3) {
                blocked=true;
                donor=receiver;
            }
        }
        assign(a,b,0);
    }

    // At 336² the 600-step plan has six complete sweeps. Give up at
    // most two planned observations per camera. Keep both final sweeps.
    void assignHigh(uint32_t& a,uint32_t& b,int percent) {
        highCredit+=2*percent;
        if(highCredit>=100) {
            highCredit-=100;
            const bool dropFirst=visits(a)>visits(b);
            uint32_t& donor=dropFirst?a:b;
            uint32_t other=dropFirst?b:a;
            uint32_t receiver=least(other);
            if(skipped[donor]<2 && visits(receiver)+1<visits(donor)) {
                ++skipped[donor];
                donor=receiver;
            }
        }
        assign(a,b,0);
    }

    int visits(int i) const { return count[id[i]]; }
};

} // namespace loopgs::igs
