#include "TSDF.h"
#include <string>
#include <fstream>

void writefile(std::string content)
{
    std::string filepath = "Log.txt";
    std::ofstream file(filepath, std::ios::app | std::ios::out);
    file << content << std::endl;
    file.close();
}

Grids::Grids(float xmin, float ymin, float zmin, float xmax, float ymax, float zmax, float voxel_size)
{
    this->voxel_size = voxel_size;
    float dx=xmax-xmin;
    float dy=ymax-ymin;
    float dz=zmax-zmin;
    x_length=(int)(dx/voxel_size)+1;
    y_length=(int)(dy/voxel_size)+1;
    z_length=(int)(dz/voxel_size)+1;
    this->xmin=xmin;
    this->ymin=ymin;
    this->zmin=zmin;
}

Vertex* Grids::get_vertex(int i, int j, int k)
{
    int bi = i / BLOCK_DIM, bj = j / BLOCK_DIM, bk = k / BLOCK_DIM;
    uint64_t key = make_block_key(bi, bj, bk);

    {
        std::lock_guard<std::mutex> lock(block_mutex);
        auto it = blocks.find(key);
        if (it != blocks.end())
        {
            return &it->second->vertices[i - bi*BLOCK_DIM][j - bj*BLOCK_DIM][k - bk*BLOCK_DIM];
        }
    }

    auto blk = std::make_unique<VertexBlock>();
    int b0 = bi * BLOCK_DIM, b1 = bj * BLOCK_DIM, b2 = bk * BLOCK_DIM;
    for (int di = 0; di <= BLOCK_DIM; di++)
    {
        float x = xmin + (b0 + di) * voxel_size;
        for (int dj = 0; dj <= BLOCK_DIM; dj++)
        {
            float y = ymin + (b1 + dj) * voxel_size;
            for (int dk = 0; dk <= BLOCK_DIM; dk++)
            {
                Vertex* v = &blk->vertices[di][dj][dk];
                v->x = x;
                v->y = y;
                v->z = zmin + (b2 + dk) * voxel_size;
            }
        }
    }
    
    std::lock_guard<std::mutex> lock(block_mutex);
    auto it = blocks.emplace(key, std::move(blk)).first;
    return &it->second->vertices[i - b0][j - b1][k - b2];
}

void Grids::Set_Param(float sdf_trunc, float depth_trunc)
{
    this->sdf_trunc=sdf_trunc;
    this->depth_trunc=depth_trunc;
    this->back_sdf_trunc=sdf_trunc*0.5;
}

void Grids::Gaussian_Integration(Gaussian& gs, float vox_scale)
{
    if(gs.means.x<xmin||gs.means.y<ymin||gs.means.z<zmin||gs.means.x>xmin+x_length*voxel_size||gs.means.y>ymin+y_length*voxel_size||gs.means.z>zmin+z_length*voxel_size)
        return;
    //if(gs.opacity<0.001)
        //return;
    float min_scale = std::min(gs.scale.x,gs.scale.y);
    float scale=std::max(gs.scale.x,gs.scale.y); //get the scale to calculate for the vertices
    if(scale>0.8)
        return;
    if(min_scale>0.3)
        scale = 0.3;
    int index_scale=(int)(scale/voxel_size+2);
    int x=(int)((gs.means.x-xmin)/voxel_size+0.5);
    int y=(int)((gs.means.y-ymin)/voxel_size+0.5);
    int z=(int)((gs.means.z-zmin)/voxel_size+0.5);//nearest Vertex for Gaussian

    gs.u = normalize(gs.u);
    gs.v = normalize(gs.v);
    gs.normal = normalize(gs.normal);
    #pragma omp parallel for collapse(3)
    for(int i=x-index_scale;i<x+index_scale;i++)
    {
        for(int j=y-index_scale;j<y+index_scale;j++)
        {
            for(int k=z-index_scale;k<z+index_scale;k++)
            {
                if(i<0||i>x_length)
                    continue;
                if(j<0||j>y_length)
                    continue;
                if(k<0||k>z_length)
                    continue;
                Vertex* vert=get_vertex(i,j,k);// The vertex to be projected
                glm::vec3 vect(vert->x-gs.means.x , vert->y-gs.means.y , vert->z-gs.means.z); //The vector from Gaussian center to Vertex
                float u_scale = abs(dot(gs.u , vect));
                float v_scale = abs(dot(gs.v , vect));
                float normalized_dist = (u_scale/gs.scale.x)*(u_scale/gs.scale.x)+(v_scale/gs.scale.y)*(v_scale/gs.scale.y);
                if(normalized_dist>9*vox_scale)//temporary parameters
                    continue; //the Vertex is out of bound of the Gaussian
                float weight = exp(gs.opacity)-1;
                //float weight =1;
                //if(weight<0.0001)
                    //continue;
                
                float GaussianDF = dot(vect , gs.normal);
                if(abs(GaussianDF) > vox_scale * voxel_size*sqrt(3))
                {
                    continue; //out of bound
                }
                else if(abs(GaussianDF) > vox_scale * voxel_size)
                {
                    // maybe out of bound (needs judging)
                    if(Vertex_near_Gaus(vert, gs, vox_scale) == false)
                    {
                        continue;
                    }
                }
                //float tGaussianDF = std::clamp(GaussianDF, -sdf_trunc, sdf_trunc);
                float tGaussianDF = GaussianDF;

                vert->tsdf = (vert->weight*vert->tsdf + tGaussianDF*weight) / (vert->weight + weight);
                vert->R = (vert->weight*vert->R + gs.R*weight) / (vert->weight + weight);
                vert->G = (vert->weight*vert->G + gs.G*weight) / (vert->weight + weight);
                vert->B = (vert->weight*vert->B + gs.B*weight) / (vert->weight + weight);
                vert->weight += weight;
                vert->seen=1;
            }
        }
    }
}

bool Grids::Vertex_near_Gaus(Vertex* vert, Gaussian& gs, float vox_scale)
{
    float x = vert->x;
    float y = vert->y;
    float z = vert->z; // coordinate of point
    bool point1 = get_DF_sign(x-vox_scale*voxel_size, y-vox_scale*voxel_size, z+vox_scale*voxel_size, gs);
    bool point2 = get_DF_sign(x+vox_scale*voxel_size, y-vox_scale*voxel_size, z+vox_scale*voxel_size, gs);
    bool point3 = get_DF_sign(x+vox_scale*voxel_size, y+vox_scale*voxel_size, z+vox_scale*voxel_size, gs);
    bool point4 = get_DF_sign(x-vox_scale*voxel_size, y+vox_scale*voxel_size, z+vox_scale*voxel_size, gs);
    bool point5 = get_DF_sign(x-vox_scale*voxel_size, y-vox_scale*voxel_size, z-vox_scale*voxel_size, gs);
    bool point6 = get_DF_sign(x+vox_scale*voxel_size, y-vox_scale*voxel_size, z-vox_scale*voxel_size, gs);
    bool point7 = get_DF_sign(x+vox_scale*voxel_size, y+vox_scale*voxel_size, z-vox_scale*voxel_size, gs);
    bool point8 = get_DF_sign(x-vox_scale*voxel_size, y+vox_scale*voxel_size, z-vox_scale*voxel_size, gs);
    if(point1==true && point2==true && point3==true && point4==true && point5==true && point6==true && point7==true && point8==true)
    {
        return false;
    }
    if(point1==false && point2==false && point3==false && point4==false && point5==false && point6==false && point7==false && point8==false)
    {
        return false;
    }
    return true;
}

bool Grids::get_DF_sign(float x, float y, float z, Gaussian& gs)
{
    glm::vec3 vect(x-gs.means.x, y-gs.means.y, z-gs.means.z);
    if(dot(vect, gs.normal)>=0)
    {
        return true;
    }
    else
    {
        return false;
    }
}

void Grids::setVoxel(Voxel& voxel,//the voxel to be set vertices
                     int i,//the index of the voxel
                     int j,
                     int k
                    )
{
    //Set the vertices of a voxel
    voxel.vert1=get_vertex(i,j,k);
    voxel.vert2=get_vertex(i+1,j,k);
    voxel.vert3=get_vertex(i,j,k+1);
    voxel.vert4=get_vertex(i+1,j,k+1);
    voxel.vert5=get_vertex(i,j+1,k);
    voxel.vert6=get_vertex(i+1,j+1,k);
    voxel.vert7=get_vertex(i,j+1,k+1);
    voxel.vert8=get_vertex(i+1,j+1,k+1);
}

void Grids::get_Voxel_Planes(Voxel& voxel, Plane& front, Plane& back, Plane& left, Plane& right, Plane& bottom, Plane& top)
{
    front.vert1=voxel.vert1;
    front.vert2=voxel.vert2;
    front.vert3=voxel.vert3;
    front.vert4=voxel.vert4;

    back.vert1=voxel.vert6;
    back.vert2=voxel.vert5;
    back.vert3=voxel.vert8;
    back.vert4=voxel.vert7;

    left.vert1=voxel.vert5;
    left.vert2=voxel.vert1;
    left.vert3=voxel.vert7;
    left.vert4=voxel.vert3;

    right.vert1=voxel.vert2;
    right.vert2=voxel.vert6;
    right.vert3=voxel.vert4;
    right.vert4=voxel.vert8;

    bottom.vert1=voxel.vert1;
    bottom.vert2=voxel.vert2;
    bottom.vert3=voxel.vert5;
    bottom.vert4=voxel.vert6;

    top.vert1=voxel.vert3;
    top.vert2=voxel.vert4;
    top.vert3=voxel.vert7;
    top.vert4=voxel.vert8;
}

void Grids::add_Plane_Lines(std::vector<Line*>& lines, Plane plane)
{
    /*
    vert3(bit3) --- vert4(bit2)
    |               |
    vert1(bit0) --- vert2(bit1)
    */
    int mask = (plane.vert1->tsdf >= 0)
             | (plane.vert2->tsdf >= 0) << 1
             | (plane.vert4->tsdf >= 0) << 2
             | (plane.vert3->tsdf >= 0) << 3;
    if (mask == 0 || mask == 15) return;
    if (mask > 7) mask = 15 - mask;

    struct { Vertex *a, *b; } E[4] = { // 4 Edges
        {plane.vert1, plane.vert2},  // E0: 1->2
        {plane.vert2, plane.vert4},  // E1: 2->4
        {plane.vert4, plane.vert3},  // E2: 4->3
        {plane.vert3, plane.vert1}   // E3: 3->1
    };

    // Look-up table
    static const int8_t T[8][4] = {
        {},                   // 0
        {0, 3, -1},           // 1
        {0, 1, -1},           // 2
        {3, 1, -1},           // 3
        {1, 2, -1},           // 4
        {0, 3, 1, 2},         // 5  (2 lines)
        {0, 2, -1},           // 6
        {2, 3, -1},           // 7
    };
    float R = (plane.vert1->R + plane.vert2->R + plane.vert3->R + plane.vert4->R) * 0.25f;
    float G = (plane.vert1->G + plane.vert2->G + plane.vert3->G + plane.vert4->G) * 0.25f;
    float B = (plane.vert1->B + plane.vert2->B + plane.vert3->B + plane.vert4->B) * 0.25f;

    for (int n = 0; n < 2; n++)
    {
        int e1 = T[mask][n * 2];
        int e2 = T[mask][n * 2 + 1];
        if (e1 < 0) break;
        Line* line = new Line;
        auto interp = [](float& x, float& y, float& z,
                         Vertex* a, Vertex* b)
        {
            float t = a->tsdf / (a->tsdf - b->tsdf);  // sdf 0 iso-surface
            x = a->x + t * (b->x - a->x);
            y = a->y + t * (b->y - a->y);
            z = a->z + t * (b->z - a->z);
        };
        interp(line->starting_x, line->starting_y, line->starting_z, E[e1].a, E[e1].b);
        interp(line->ending_x, line->ending_y, line->ending_z, E[e2].a, E[e2].b);
        line->R = R;
        line->G = G;
        line->B = B;
        lines.push_back(line);
    }
}

void Grids::Searching_for_Triangles(std::vector<Point>& points, std::vector<Triangle>& triangles, std::vector<Color>& colors, std::vector<Line*>& lines)
{
    size_t lines_num = lines.size();
    if(lines_num == 0)
        return;

    size_t points_num = points.size();
    size_t remaining = lines_num;
    constexpr float eps2 = 1e-6f; // 0.001²
    
    std::vector<Point> ring;
    while(remaining > 0)
    {
        Line* seed = nullptr;
        for(size_t i=0;i<lines_num;i++)
        {
            if (!lines[i]->added)
            {
                seed = lines[i];
                break;
            }
        } // find the first unadded line as seed
        ring.clear();
        Point start, end;
        auto push_point = [&](float x, float y, float z)
        {
            Point p{x, y, z, points_num++};
            points.push_back(p);
            ring.push_back(p);
            return p;
        };
        start = push_point(seed->starting_x, seed->starting_y, seed->starting_z);
        end = push_point(seed->ending_x, seed->ending_y, seed->ending_z);
        colors.emplace_back(seed->R, seed->G, seed->B);
        colors.emplace_back(seed->R, seed->G, seed->B);
        seed->added = 1;
        remaining--;

        bool closed = false;
        while (!closed)
        {
            bool found = false;
            auto try_connect = [&](Line* L,
                                   float match_x, float match_y, float match_z,
                                   float next_x, float next_y, float next_z) -> bool
            {
                float dx = end.x - match_x;
                float dy = end.y - match_y;
                float dz = end.z - match_z;
                if (dx * dx + dy * dy + dz * dz >= eps2) return false;
                float sx = start.x - next_x;
                float sy = start.y - next_y;
                float sz = start.z - next_z;
                if (sx * sx + sy * sy + sz * sz < eps2) {
                    closed = true;
                    L->added = 1;
                    remaining--;
                    return true;
                }
                end = push_point(next_x, next_y, next_z);
                colors.emplace_back(L->R, L->G, L->B);
                L->added = 1;
                remaining--;
                return true;
            };

            for (size_t i = 0; i < lines_num; i++)
            {
                if (lines[i]->added)
                    continue;
                Line* L = lines[i];
                if (try_connect(L, L->starting_x, L->starting_y, L->starting_z,
                                   L->ending_x,   L->ending_y,   L->ending_z))
                    { found = true; break; }
                if (try_connect(L, L->ending_x, L->ending_y, L->ending_z,
                                   L->starting_x, L->starting_y, L->starting_z))
                    { found = true; break; }
            }
            if (!found) break;
        }

        size_t k = ring.size();
        if (k >= 3)
        {
            for (size_t i = 0; i < k - 2; i++)
            {
                triangles.push_back({ring[0].index, ring[i + 1].index, ring[i + 2].index});
            }
        }
    }
}

void Grids::clear_Voxel(Voxel& voxel)
{
    for(size_t i=0;i<voxel.lines.size();i++)
    {
        delete voxel.lines[i];
    }
    voxel.lines.clear();
}

bool Grids::seen(Voxel& voxel)
{
    //writefile(std::to_string(voxel.vert1->weight));
    if(voxel.vert1->seen==0 || voxel.vert1->weight<0.05)
        return 0;
    if(voxel.vert2->seen==0 || voxel.vert2->weight<0.05)
        return 0;
    if(voxel.vert3->seen==0 || voxel.vert3->weight<0.05)
        return 0;
    if(voxel.vert4->seen==0 || voxel.vert4->weight<0.05)
        return 0;
    if(voxel.vert5->seen==0 || voxel.vert5->weight<0.05)
        return 0;
    if(voxel.vert6->seen==0 || voxel.vert6->weight<0.05)
        return 0;
    if(voxel.vert7->seen==0 || voxel.vert7->weight<0.05)
        return 0;
    if(voxel.vert8->seen==0 || voxel.vert8->weight<0.05)
        return 0;
    return 1;
}

Vertex* Grids::get_vertex_ro(int i, int j, int k)
{
    if (i < 0 || i >= x_length || j < 0 || j >= y_length || k < 0 || k >= z_length)
        return nullptr;
    int bi = i / BLOCK_DIM, bj = j / BLOCK_DIM, bk = k / BLOCK_DIM;
    uint64_t key = make_block_key(bi, bj, bk);
    auto it = blocks.find(key);
    if (it == blocks.end()) return nullptr;
    return &it->second->vertices[i - bi * BLOCK_DIM][j - bj * BLOCK_DIM][k - bk * BLOCK_DIM];
}

void Grids::Smooth_TSDF(int iterations, float lambda)
{
    const int off[6][3] = {
        {1,0,0}, {-1,0,0}, {0,1,0}, {0,-1,0}, {0,0,1}, {0,0,-1}
    };

    for (int iter = 0; iter < iterations; iter++) {
        for (auto& [key, blk] : blocks) {
            int bi = (int)((key >> 40) & 0xFFFFF);
            int bj = (int)((key >> 20) & 0xFFFFF);
            int bk = (int)(key & 0xFFFFF);
            for (int di = 0; di <= BLOCK_DIM; di++) {
                int i = bi * BLOCK_DIM + di;
                if (i >= x_length) continue;
                for (int dj = 0; dj <= BLOCK_DIM; dj++) {
                    int j = bj * BLOCK_DIM + dj;
                    if (j >= y_length) continue;
                    for (int dk = 0; dk <= BLOCK_DIM; dk++) {
                        int k = bk * BLOCK_DIM + dk;
                        if (k >= z_length) continue;
                        Vertex* v = &blk->vertices[di][dj][dk];
                        if (v->weight < 0.00f) continue;
                        float sum = v->tsdf;
                        int count = 1;
                        for (int d = 0; d < 6; d++) {
                            Vertex* nb = get_vertex_ro(
                                i + off[d][0], j + off[d][1], k + off[d][2]);
                            if (nb && nb->weight >= 0.02f) {
                                sum += nb->tsdf;
                                count++;
                            }
                        }
                        // Gauss-Seidel
                        v->tsdf += lambda * (sum / count - v->tsdf);
                    }
                }
            }
        }
    }
}

void TSDF::addGrids(float xmin, float ymin, float zmin, float xmax, float ymax, float zmax, float voxel_size, float sdf_trunc, float depth_trunc)
{
    if(grids==NULL)
    {
        Grids* new_g=new Grids(xmin, ymin, zmin, xmax, ymax, zmax, voxel_size);
        new_g->Set_Param(sdf_trunc,depth_trunc);
        grids=new Grids*[1];
        grids[0]=new_g;
        grids_num++;
    }
    else
    {

    }
}

void TSDF::Gaussian_Integration(const glm::vec3 means, const glm::vec3 sh, const glm::vec3 normal, const glm::vec3 u, const glm::vec3 v, const glm::vec2 scale, const float opacity, float vox_scale)
{
    gs.means.x=means.x;
    gs.means.y=means.y;
    gs.means.z=means.z;
    
    //convert sh to RGB
    glm::vec3 rgb = SH_C0 * sh + 0.5f;
    gs.R = std::max(rgb.x, 0.0f);
    gs.G = std::max(rgb.y, 0.0f);
    gs.B = std::max(rgb.z, 0.0f);

    gs.normal.x=normal.x;
    gs.normal.y=normal.y;
    gs.normal.z=normal.z;
    gs.u.x=u.x;
    gs.u.y=u.y;
    gs.u.z=u.z;
    gs.v.x=v.x;
    gs.v.y=v.y;
    gs.v.z=v.z;
    gs.scale.x=scale.x;
    gs.scale.y=scale.y;
    gs.opacity=opacity;
    for(int i=0;i<grids_num;i++)
    {
        grids[i]->Gaussian_Integration(gs, vox_scale);
    }
}

void TSDF::Marching_Cubes()
{
    for(int n=0;n<grids_num;n++)
    {
        auto& g = *grids[n];
        g.Smooth_TSDF(5, 0.5f);
        for (const auto& kv : g.get_blocks())
        {
            uint64_t key = kv.first;
            int bi = (int)((key >> 40) & 0xFFFFF);
            int bj = (int)((key >> 20) & 0xFFFFF);
            int bk = (int)(key & 0xFFFFF);

            int i0 = bi * BLOCK_DIM;
            int j0 = bj * BLOCK_DIM;
            int k0 = bk * BLOCK_DIM;
            int i1 = std::min(i0 + BLOCK_DIM, g.x_length);
            int j1 = std::min(j0 + BLOCK_DIM, g.y_length);
            int k1 = std::min(k0 + BLOCK_DIM, g.z_length);

            for (int i = i0; i < i1; i++)
            {
                for (int j = j0; j < j1; j++)
                {
                    for (int k = k0; k < k1; k++)
                    {
                        g.setVoxel(vox, i, j, k);
                        if (!g.seen(vox)) continue;

                        bool all_pos = true, all_neg = true;
                        Vertex* vs[8] = {vox.vert1, vox.vert2, vox.vert3,
                                         vox.vert4, vox.vert5, vox.vert6,
                                         vox.vert7, vox.vert8};
                        for (int v = 0; v < 8; v++)
                        {
                            if (vs[v]->tsdf >= 0) all_neg = false;
                            else all_pos = false;
                        }
                        if (all_pos || all_neg) continue;

                        g.get_Voxel_Planes(vox, front, back, left, right, bottom, top);
                        g.add_Plane_Lines(vox.lines, front);
                        g.add_Plane_Lines(vox.lines, back);
                        g.add_Plane_Lines(vox.lines, left);
                        g.add_Plane_Lines(vox.lines, right);
                        g.add_Plane_Lines(vox.lines, bottom);
                        g.add_Plane_Lines(vox.lines, top);
                        g.Searching_for_Triangles(points, triangles, colors, vox.lines);
                        g.clear_Voxel(vox);
                    }
                }
            }
        }
    }
    clearGrids();//Clear the storage
}

void TSDF::clearGrids()
{
    for(int i=0;i<grids_num;i++)
    {
        delete grids[i];
    }
    delete[] grids;
    grids=NULL;
}

py::array_t<float> TSDF::getPoints()
{
    std::vector<std::ptrdiff_t> shape = { static_cast<std::ptrdiff_t>(points.size()), 3 };
    py::array_t<float> arr(shape);
    auto buf = arr.mutable_unchecked<2>();
    for (size_t i=0; i<points.size(); i++) 
    {
        buf(i,0) = points[i].x;
        buf(i,1) = points[i].y;
        buf(i,2) = points[i].z;
    }
    return arr;
}

py::array_t<float> TSDF::getColors()
{
    std::vector<std::ptrdiff_t> shape = { static_cast<std::ptrdiff_t>(colors.size()), 3 };
    py::array_t<float> arr(shape);
    auto buf = arr.mutable_unchecked<2>();
    for (size_t i=0; i<colors.size(); i++) 
    {
        buf(i,0) = colors[i].R;
        buf(i,1) = colors[i].G;
        buf(i,2) = colors[i].B;
    }
    return arr;
}

py::array_t<int> TSDF::getTriangles() 
{
    std::vector<std::ptrdiff_t> shape = { static_cast<std::ptrdiff_t>(triangles.size()), 3 };
    py::array_t<int> arr(shape);
    auto buf = arr.mutable_unchecked<2>();
    for (size_t i=0; i<triangles.size(); i++)
    {
        buf(i,0) = static_cast<int>(triangles[i].v1);
        buf(i,1) = static_cast<int>(triangles[i].v2);
        buf(i,2) = static_cast<int>(triangles[i].v3);
    }
    return arr;
}