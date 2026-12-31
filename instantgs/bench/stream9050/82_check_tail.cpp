// Host-only check of remaining-budget allocation with delayed final cameras.
#include "../../InstantGS-Studio/app_src/vk_igs/igs_visit_budget.h"
#ifdef NDEBUG
#error "Run the host checks with assertions enabled"
#endif
#include <cassert>
#include <cstdio>
#include <numeric>
using loopgs::igs::VisitBudget;

int main() {
    std::mt19937 rng(82);
    constexpr int targets[][2]={{16,16},{20,20},{24,24},{28,28},
                                {12,18},{14,17},{12,20},{20,22}};
    int tests=0;
    for(int first:{300,365,378,393,420,479,480})for(auto [goal,cover]:targets) {
        ++tests;
        std::vector<std::string> paths;
        for(int i=0;i<40;i++)paths.push_back("clip/raw_"+std::to_string(1000+i));
        VisitBudget budget;
        assert(budget.bind(std::vector<std::string>(paths.begin(),paths.begin()+32),32));
        for(int i=0;i<first;i++) {
            uint32_t a=i%32,b=(a+9)%32;
            budget.assign(a,b,25);
        }
        // A solver may permute the final view rows.
        std::shuffle(paths.begin(),paths.end(),rng);
        assert(budget.bind(paths,40));
        std::vector<VisitBudget::Pair> plan(600);
        std::array<int,40> order{};
        std::iota(order.begin(),order.end(),0);
        for(int i=0;i<600;i+=20) {
            std::shuffle(order.begin(),order.end(),rng);
            for(int j=0;j<40;j++)plan[i+j/2][j%2]=order[j];
        }
        auto before=budget.forecast(plan,first,480,40);
        auto after=before;
        const int edits=budget.coverTail(after,first,first,480,goal,1);
        assert(edits>=0 && edits<=480-first);
        if(first==480)assert(!edits);
        int changes=0;
        for(int k=0;k<600;k++) {
            assert(after[k][0]!=after[k][1]);
            for(int j=0;j<2;j++)if(before[k][j]!=after[k][j]) {
                assert(k>=first && k<480);
                assert(paths[before[k][j]]<"clip/raw_1032");
                assert(paths[after[k][j]]>="clip/raw_1032");
                ++changes;
            }
        }
        assert(changes==edits);
        before=after;
        // Check the actual deficit against the plan after the 168² transfers.
        // A disabled scheduler would pass the per-view 4..8 limits alone.
        std::array<int,40> planned{},added{};
        for(int i=0;i<40;++i)planned[i]=budget.visits(i);
        for(int k=first;k<600;++k)for(auto i:before[k])++planned[i];
        auto noDebt=before;
        assert(budget.coverTail(noDebt,first,480,560,6,2,16,2)==0);
        assert(noDebt==before);
        const int hd=budget.coverTail(after,first,480,560,cover,2,16,2);
        if(first==480)assert(hd>0);
        std::array<int,40> visits{};
        changes=0;
        for(int k=0;k<600;k++) {
            assert(after[k][0]!=after[k][1]);
            for(int j=0;j<2;j++) {
                if(k>=480)++visits[after[k][j]];
                if(after[k][j]!=before[k][j]) {
                    assert(k>=480 && k<560);
                    assert(paths[before[k][j]]<"clip/raw_1024");
                    assert(paths[after[k][j]]>="clip/raw_1024");
                    auto receiver=after[k][j];
                    ++added[receiver];
                    assert(added[receiver]<=2);
                    assert(planned[receiver]+added[receiver]<=cover);
                    for(int p:{k-1,k+1})if(p>=first)
                        for(auto v:after[p])assert(v!=receiver);
                    ++changes;
                }
            }
        }
        assert(changes==hd);
        for(int v:visits)assert(v>=4 && v<=8);
        for(int i=0;i<40;i++)if(paths[i]>="clip/raw_1032")assert(budget.visits(i)==0);
    }
    std::printf("%d timing, deficit and camera-reordering tests passed\n",tests);
}
