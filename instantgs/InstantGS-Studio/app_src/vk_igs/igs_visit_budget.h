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

    using Pair=std::array<uint32_t,2>;

    // Once all 40 cameras are registered, simulate the unchanged remainder
    // including the six HD sweeps. Never borrow a view from a future prefix.
    std::vector<Pair> forecast(std::vector<Pair> pairs,int first,int lowEnd,int rate) const {
        auto shadow=*this;
        for(int k=first;k<lowEnd;++k)
            shadow.assign(pairs[k][0],pairs[k][1],rate);
        return pairs;
    }

    // Redistribute only actual opportunities left in [begin,end). Projected
    // counts include all scheduled views to avoid paying the same debt twice.
    int coverTail(std::vector<Pair>& pairs,int first,int begin,int end,int goal,
                  int reserve,int tailSize=8,int gainCap=40) const {
        if(size!=40 || first<0 || first>begin || begin>=end || end>int(pairs.size()) ||
           tailSize<1 || tailSize>=size)return 0;
        std::array<int,40> projected{},left{},gained{};
        std::array<int,40> order{};
        for(int i=0;i<size;++i) {
            projected[i]=visits(i);
            order[i]=i;
        }
        // Raw filenames have zero-padded frame IDs. Solver row order can change.
        std::sort(order.begin(),order.end(),[&](int a,int b){return names[id[a]]<names[id[b]];});
        std::array<bool,40> late{};
        for(int i=size-tailSize;i<size;++i)late[order[i]]=true;
        for(int k=first;k<int(pairs.size());++k)for(auto i:pairs[k]) {
            ++projected[i];
            if(k>=begin && k<end)++left[i];
        }
        std::vector<bool> used(pairs.size());
        int edits=0;
        for(;;) {
            // Maximize deficit first, then prefer donors with spare visits.
            int best=0,at=-1,side=0,next=0;
            for(int k=begin;k<end;++k)if(!used[k])for(int j=0;j<2;++j) {
                const auto donor=pairs[k][j];
                if(late[donor] || left[donor]<=reserve)continue;
                for(int r=size-tailSize;r<size;++r) {
                    const uint32_t i=order[r];
                    const int gap=goal-projected[i];
                    if(gap<=0 || gained[i]>=gainCap || projected[donor]<=projected[i]+1 || i==pairs[k][1-j])continue;
                    const auto contains=[&](int p){return pairs[p][0]==i || pairs[p][1]==i;};
                    if((k>first && contains(k-1)) || (k+1<int(pairs.size()) && contains(k+1)))continue;
                    const int score=gap*2048+projected[donor];
                    if(score>best) { best=score; at=k; side=j; next=int(i); }
                }
            }
            if(at<0)break;
            auto& donor=pairs[at][side];
            --projected[donor];
            --left[donor];
            donor=uint32_t(next);
            ++projected[next];
            ++gained[next];
            used[at]=true;
            ++edits;
        }
        return edits;
    }

    int visits(int i) const { return count[id[i]]; }
};


struct QuickPosePlan {
    static constexpr int steps=240, first=80, second=120, last=168;
    static int limit(int n) {return n==16?first:n==32?second:last;}
    static int next(int n) {return n==16?32:n==32?36:40;}

    // Only the eight HD steps before the last two complete sweeps can
    // donate visits. Never change an IM01 final read or exhaust a donor.
    static int reinforceEnd(std::vector<VisitBudget::Pair>& plan,int count) {
        if(plan.size()!=steps || count<=0)return 0;
        std::array<int,40> visits{},hd{};
        for(int k=0;k<steps;++k)for(auto i:plan[k]) {
            if(i>=40)return 0;
            ++visits[i];
            if(k>=192)++hd[i];
        }
        bool used[8]{};
        int changed=0;
        for(int pass=0;pass<std::min(4,count);++pass) {
            uint32_t target=39-pass%2;
            int at=-1,side=0,best=0;
            for(int k=192;k<200;++k) {
                if(used[k-192])continue;
                bool nearby=false;
                for(int p=k-1;p<=k+1;++p)
                    nearby|=plan[p][0]==target || plan[p][1]==target;
                if(nearby)continue;
                for(int j=0;j<2;++j) {
                    const auto old=plan[k][j];
                    if(old<32 && hd[old]>2 && visits[old]>visits[target]+1 && visits[old]>best) {
                        at=k; side=j; best=visits[old];
                    }
                }
            }
            if(at<0)continue;
            auto& current=plan[at][side];
            --hd[current]; --visits[current];
            current=target;
            ++hd[current]; ++visits[current];
            used[at-192]=true;
            ++changed;
        }
        return changed;
    }

    // Build the whole two-view sequence before the first submit. The same
    // shuffled sweeps and visit credits as the adaptive path now advance
    // only at fixed step boundaries. Preserve the final IM01 reads.
    template<class Plan>
    static std::vector<VisitBudget::Pair> build(const Plan& base) {
        if(base.size()!=steps)return {};
        std::vector<VisitBudget::Pair> result(steps);
        std::vector<std::string> ids;
        VisitBudget budget;
        std::mt19937 rng(6060);
        std::vector<uint32_t> pool;
        size_t cursor=0;
        for(int k=0;k<steps;++k) {
            int n=k<first?16:k<second?32:k<last?36:40;
            if(int(ids.size())!=n) {
                while(int(ids.size())<n)ids.push_back(std::to_string(ids.size()));
                if(!budget.bind(ids,n))return {};
                pool.resize(n);
                for(int i=0;i<n;++i)pool[i]=uint32_t(i);
                cursor=pool.size();
            }
            auto& p=result[k];
            if(k<last) {
                if(cursor+2>pool.size()) {
                    std::shuffle(pool.begin(),pool.end(),rng);
                    cursor=0;
                }
                p={pool[cursor],pool[cursor+1]};
                cursor+=2;
            } else p={uint32_t(base[k].ia),uint32_t(base[k].ib)};
            budget.assign(p[0],p[1],k<last?25:k<192?40:0);
            if(p[0]>=uint32_t(n) || p[1]>=uint32_t(n) || p[0]==p[1])return {};
        }
        return result;
    }
};

} // namespace loopgs::igs
