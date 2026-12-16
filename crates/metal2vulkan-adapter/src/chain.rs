//! Edits of `pNext` chains the consumer owns, made for the length of one call and undone after.
//!
//! The adapter has to hide structures an old driver does not know (the Vulkan 1.2 and 1.3 feature
//! and property structures) and to add the extension structures that stand for them. Chains are
//! passed as `const` pointers, so a copy would need the size of every structure in them; this crate
//! knows only its own. It edits the links in place instead, and puts every link back when the
//! [`Edit`] drops. This is sound for a consumer (the runtime) that builds each chain on its own
//! stack for the call, and not for one that shares a chain between threads: the module docs of
//! the crate say so.

use ash::vk;
use std::ffi::c_void;
use std::ptr;

/// The header every structure of a chain starts with.
#[repr(C)]
pub struct Node {
    /// `sType`.
    pub s_type: vk::StructureType,
    /// `pNext`.
    pub p_next: *mut Node,
}

/// The first structure of type `ty` in the chain that starts at `head`.
///
/// # Safety
/// `head` is null or the head of a valid chain.
pub unsafe fn find(head: *const c_void, ty: vk::StructureType) -> *mut Node {
    let mut at = head as *mut Node;
    while !at.is_null() {
        // SAFETY: by the caller, every node of the chain is a valid structure.
        unsafe {
            if (*at).s_type == ty {
                return at;
            }
            at = (*at).p_next;
        }
    }
    ptr::null_mut()
}

/// A set of link edits, undone in reverse order on drop.
#[derive(Default)]
pub struct Edit {
    undo: Vec<(*mut *mut Node, *mut Node)>,
}

impl Edit {
    /// No edits.
    pub fn new() -> Edit {
        Edit::default()
    }

    /// Unlink every structure of one of `types` from the chain whose first link is `head`; the
    /// unlinked structures keep their own `pNext`. Returns them, in chain order.
    ///
    /// # Safety
    /// `head` points to the first link of a valid chain, and nothing else uses the chain until
    /// the edit drops.
    pub unsafe fn detach(&mut self, head: *mut *mut Node, types: &[vk::StructureType]) -> Vec<*mut Node> {
        let mut removed = Vec::new();
        let mut slot = head;
        // SAFETY: by the caller.
        unsafe {
            while !(*slot).is_null() {
                let node = *slot;
                if types.contains(&(*node).s_type) {
                    self.undo.push((slot, node));
                    removed.push(node);
                    *slot = (*node).p_next;
                } else {
                    slot = ptr::addr_of_mut!((*node).p_next);
                }
            }
        }
        removed
    }

    /// Link `node` (and what follows it) at the end of the chain whose first link is `head`.
    ///
    /// # Safety
    /// As [`Edit::detach`]; `node` is a valid chain that outlives the edit.
    pub unsafe fn append(&mut self, head: *mut *mut Node, node: *mut Node) {
        if node.is_null() {
            return;
        }
        let mut slot = head;
        // SAFETY: by the caller.
        unsafe {
            while !(*slot).is_null() {
                slot = ptr::addr_of_mut!((**slot).p_next);
            }
            self.undo.push((slot, ptr::null_mut()));
            *slot = node;
        }
    }
}

impl Drop for Edit {
    fn drop(&mut self) {
        while let Some((slot, original)) = self.undo.pop() {
            // SAFETY: the slot was valid when recorded and the caller keeps the chain alive
            // through the edit.
            unsafe { *slot = original };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(ty: i32) -> Node {
        Node {
            s_type: vk::StructureType::from_raw(ty),
            p_next: ptr::null_mut(),
        }
    }

    fn types(head: *mut Node) -> Vec<i32> {
        let mut out = Vec::new();
        let mut at = head;
        while !at.is_null() {
            // SAFETY: the test's nodes.
            unsafe {
                out.push((*at).s_type.as_raw());
                at = (*at).p_next;
            }
        }
        out
    }

    #[test]
    fn detach_and_append_are_undone() {
        let (mut a, mut b, mut c, mut d, mut x) = (node(1), node(2), node(3), node(4), node(9));
        a.p_next = &mut b;
        b.p_next = &mut c;
        c.p_next = &mut d;
        let mut head: *mut Node = &mut a;
        {
            let mut edit = Edit::new();
            // SAFETY: the chain above.
            unsafe {
                // The head itself, and two neighbours, go.
                let gone = edit.detach(&mut head, &[vk::StructureType::from_raw(1), vk::StructureType::from_raw(2), vk::StructureType::from_raw(4)]);
                assert_eq!(gone.len(), 3);
                assert_eq!(types(head), vec![3]);
                edit.append(&mut head, &mut x);
                assert_eq!(types(head), vec![3, 9]);
            }
        }
        assert_eq!(types(head), vec![1, 2, 3, 4]);
        assert!(x.p_next.is_null());
    }

    #[test]
    fn find_walks_the_chain() {
        let (mut a, mut b) = (node(5), node(6));
        a.p_next = &mut b;
        // SAFETY: the chain above.
        unsafe {
            assert_eq!(find(ptr::from_mut(&mut a).cast(), vk::StructureType::from_raw(6)), ptr::from_mut(&mut b));
            assert!(find(ptr::from_mut(&mut a).cast(), vk::StructureType::from_raw(7)).is_null());
        }
    }
}
